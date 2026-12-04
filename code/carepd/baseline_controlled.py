# -*- coding: utf-8 -*-
"""可比性对照：三种受监督骨干，全部吃 30×17×3 原始关节，同样官方折、50ep、窗级评估。
 A) TCN         —— 1D 时序卷积 + 注意力池化（简单强基线，非扩散）
 B) EncOnly     —— 本文的共享编码器 + 三任务头，但去掉扩散损失（纯监督版）
 C) TCN+Diff    —— TCN 骨干 + 扩散去噪损失（检验「扩散目标本身」是否带来增益）
注：A/B/C 都不含任务条件码，因此这是「骨干/目标函数」层面的公平对照。"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import fold_file, PROC, DEVICE, metrics_sev, metrics_med

FEAT = ["cadence", "step_len", "step_len_std", "step_w", "step_w_std", "step_time",
        "speed", "foot_lift", "stoop", "arm_swing", "emos_min", "emos_std",
        "stride_cv", "step_asym", "head_range"]


class TCNBackbone(nn.Module):
    def __init__(self, n_dim=51, ch=192, n_cls=4, n_feat=15):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_dim, ch), nn.SiLU())
        self.convs = nn.Sequential(
            nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.sev = nn.Linear(ch, n_cls)
        self.med = nn.Linear(ch, 1)
        self.feat = nn.Linear(ch, n_feat)
        self.beta = nn.Linear(32, ch); self.time = nn.Linear(32, ch)
        self.n_dim = n_dim
        self.den = nn.Sequential(nn.Linear(ch * 30, ch), nn.SiLU(), nn.Linear(ch, n_dim * 30))

    def t_emb(self, t):
        half = 16
        f = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None].float() * f[None]
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

    def forward(self, x):
        h = self.convs(self.embed(x).permute(0, 2, 1))
        z = self.pool(h).squeeze(-1)
        return self.sev(z), self.med(z).squeeze(-1), self.feat(z), h

    def denoise(self, h, t):
        out = self.den((h * (1 + self.time(self.t_emb(t)).unsqueeze(-1)) +
                        self.beta(self.t_emb(t)).unsqueeze(-1)).permute(0, 2, 1).reshape(h.size(0), -1))
        return out.reshape(h.size(0), 30, self.n_dim)


def run(cohort, protocol, mode, epochs, seed):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    flat = int(np.prod(joints.shape[1:]))
    ys, ps, allsubj = [], [], []
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        X3 = X.reshape(len(joints), 30, 51)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        n_cls = int(sev[sev >= 0].max()) + 1
        model = TCNBackbone(n_cls=n_cls).to(DEVICE)
        valid = sev[tr] >= 0
        tr_idx = np.where(tr)[0][valid]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), 128):
                idx = perm[b0:b0 + 128]
                xb = X3[idx]
                sl, ml, fl, h = model(xb)
                sb = torch.tensor(sev[idx], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[idx], dtype=torch.long, device=DEVICE)
                loss = F.cross_entropy(sl, sb) + F.binary_cross_entropy_with_logits(ml.float(), mb.float()) \
                       + F.smooth_l1_loss(fl, Fn[idx])
                if mode == "tcn_diff":
                    t = torch.randint(0, 1000, (len(idx),), device=DEVICE)
                    noise = torch.randn_like(xb)
                    at = alphas[t].view(-1, 1, 1)
                    xt = at.sqrt() * xb + (1 - at).sqrt() * noise
                    eps = model.denoise(h, t)
                    loss = loss + F.mse_loss(eps, noise)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0][sev[te] >= 0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 256):
                idx = te_idx[b0:b0 + 256]
                sl, ml, fl, _ = model(X3[idx])
                ys.append(sev[idx]); ps.append(sl.argmax(-1).cpu().numpy()); allsubj.append(subj[idx])
    y = np.concatenate(ys); p = np.concatenate(ps); s = np.concatenate(allsubj)
    m = metrics_sev(y, p)
    print(f"{cohort:8s} {protocol:6s} {mode:9s} sev win F1 {m['f1']:.3f} acc {m['acc']:.3f} κ {m['kappa']:.3f}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="+", default=[
        "BMCLab|6fold|tcn", "BMCLab|6fold|tcn_diff",
        "PD-GaM|6fold|tcn", "PD-GaM|6fold|tcn_diff"])
    args = ap.parse_args()
    for job in args.jobs:
        c, p, m = job.split("|")
        run(c, p, m, args.epochs, args.seed)


if __name__ == "__main__":
    main()
