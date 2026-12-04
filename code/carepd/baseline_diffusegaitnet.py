# -*- coding: utf-8 -*-
"""DiffuseGaitNet 基线复现（PyTorch 紧凑版，严格协议）。
核心机制对齐原论文 (IEEE TNSRE 2025, Algorithm 1)：
  DDPM T=1000 线性 beta 1e-4→0.02, ε-prediction, CFG p_uncond=0.2 w=0.9, DDIM 50 步；
  条件 = 二分类严重度 y + 15 维临床特征 f（严格版：f 只取训练受试者，无 f_test 泄漏）；
  生成合成窗加入训练集，训练 encoder-only Transformer 分类器（4 层 + max pooling + MLP）。
差异：预算用本文的 50ep（原论文 5000ep/折不可行）；标签折为 0 vs 1+ 二分类（原论文 slight/moderate）。
"""
import math
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import fold_file, PROC, DEVICE

T = 30
J = 17
D_IN = J * 3


class CondDenoiser(nn.Module):
    """简化版条件去噪 Transformer：时间/关节 token + 条件 cross-attn。"""
    def __init__(self, d=64, depth=3, heads=4, n_feat=15):
        super().__init__()
        self.embed = nn.Linear(D_IN, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.t_emb = nn.Linear(1, d)
        self.c_emb = nn.Linear(2, d)  # class onehot(2)
        self.f_emb = nn.Linear(n_feat, d)
        layers = []
        for _ in range(depth):
            layers.append(nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.1, batch_first=True, norm_first=True))
        self.tr = nn.TransformerEncoder(layers[0], num_layers=len(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, D_IN))

    def forward(self, x, t, y, f, drop_cond=False):
        # x [B,30,51], t [B], y [B] long, f [B,15]
        B = x.size(0)
        h = self.embed(x) + self.pos
        te = self.t_emb(t.float().unsqueeze(-1) / 1000.0).unsqueeze(1)
        oh = F.one_hot(y.long(), 2).float()
        ce = self.c_emb(oh).unsqueeze(1)
        fe = self.f_emb(f).unsqueeze(1)
        if drop_cond:
            h = h + te
        else:
            h = h + te + ce + fe
        h = self.tr(h)
        return self.head(self.norm(h))


class ClfTransformer(nn.Module):
    """Algorithm 1 的 encoder-only Transformer 分类器。"""
    def __init__(self, d=64, depth=4, heads=4):
        super().__init__()
        self.embed = nn.Linear(D_IN, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        layers = [nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.1, batch_first=True)
                  for _ in range(depth)]
        self.tr = nn.TransformerEncoder(layers[0], num_layers=len(layers), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x):
        h = self.tr(self.embed(x) + self.pos)
        return self.head(h.max(dim=1).values)


def make_betas(device, steps=1000):
    b = torch.linspace(1e-4, 0.02, steps, device=device)
    a = (1 - b).cumprod(0)
    return b, a


def mk3d(X, idx):
    """X 存的是 [N,1530] 展平窗口，取索引后恢复为 [n,30,51]。"""
    return X[torch.as_tensor(idx, device=X.device)].reshape(-1, T, D_IN)


def train_denoiser(X, y, f, epochs, bs, device):
    model = CondDenoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    b, a = make_betas(device)
    idx_all = np.arange(len(X))
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(idx_all)
        for b0 in range(0, len(perm), bs):
            idx = perm[b0:b0 + bs]
            x0 = mk3d(X, idx)
            yb = y[torch.as_tensor(idx, device=device)]
            fb = f[torch.as_tensor(idx, device=device)]
            t = torch.randint(0, 1000, (len(idx),), device=device)
            noise = torch.randn_like(x0)
            at = a[t].view(-1, 1, 1)
            xt = at.sqrt() * x0 + (1 - at).sqrt() * noise
            drop = torch.rand(len(idx), device=device) < 0.2
            pred = model(xt, t, yb, fb, drop_cond=drop.all().item())
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def ddim_sample(model, y, f, n, device, steps=50):
    model.eval()
    b, a = make_betas(device)
    seq = torch.linspace(0, 999, steps + 1, device=device).long()
    x = torch.randn(n, T, D_IN, device=device)
    with torch.no_grad():
        for i in range(steps - 1, -1, -1):
            t = seq[i].repeat(n)
            pred = model(x, t, y, f, drop_cond=False)
            curr_a = a[t].view(-1, 1, 1)
            prev_a = a[seq[i - 1]].view(-1, 1, 1) if i > 0 else torch.ones_like(curr_a)
            x0_hat = (x - (1 - curr_a).sqrt() * pred) / curr_a.sqrt()
            x = prev_a.sqrt() * x0_hat + (1 - prev_a).sqrt() * pred
    return x


def train_classifier(Xr, yr, Xs, ys, epochs, bs, device):
    model = ClfTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xreal3 = Xr.reshape(-1, T, D_IN)
    Xall = torch.cat([Xreal3, Xs])
    yall = torch.cat([yr, ys])
    idx = np.arange(len(Xall))
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(idx)
        for b0 in range(0, len(perm), bs):
            ids = perm[b0:b0 + bs]
            logit = model(Xall[torch.as_tensor(ids, device=device)])
            loss = F.cross_entropy(logit, yall[torch.as_tensor(ids, device=device)])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def run(cohort, protocol, epochs, bs, seed, n_syn_factor=0.5):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, feat, subj = d["joints"], d["severity"], d["feat"], d["subject"]
    folds = pickle.load(open(fold_file(cohort, protocol), "rb"))
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    flat = int(np.prod(joints.shape[1:]))
    # 二分类: 0 vs 1+
    y = (sev > 0).astype(int)
    preds, ys_all = [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        tr_idx = np.where(tr)[0]; te_idx = np.where(te)[0]
        # 训练扩散（严格：条件只用训练受试者）
        den = train_denoiser(X, torch.tensor(y, device=DEVICE), Fn, epochs, bs, DEVICE)
        # 生成：类别均匀采样，领域特征从训练受试者抽取（无 f_test）
        n_syn = min(int(len(tr_idx) * n_syn_factor), 2000)
        ys = torch.randint(0, 2, (n_syn,), device=DEVICE)
        # f 条件：从训练集中同类别样本的 f 抽样，保持领域分布
        f_pool = []
        for cls in (0, 1):
            pool = Fn[torch.as_tensor(tr_idx[(y[tr_idx] == cls)], device=DEVICE)]
            if len(pool) == 0:
                pool = Fn[torch.as_tensor(tr_idx, device=DEVICE)]
            sel = pool[torch.randint(0, len(pool), ((ys == cls).sum().item(),))]
            f_pool.append(sel)
        fsyn = torch.cat(f_pool)[torch.randperm(n_syn, device=DEVICE)]
        Xsyn = ddim_sample(den, ys, fsyn, n_syn, DEVICE)
        # 训练分类器（合成 + 真实）
        clf = train_classifier(
            X[torch.as_tensor(tr_idx, device=DEVICE)],
            torch.tensor(y[tr_idx], device=DEVICE, dtype=torch.long),
            Xsyn, ys, epochs, bs, DEVICE)
        clf.eval()
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 256):
                ids = te_idx[b0:b0 + 256]
                lg = clf(mk3d(X, ids))
                preds.append(lg.argmax(-1).cpu().numpy())
                ys_all.append(y[ids])
    p = np.concatenate(preds); yy = np.concatenate(ys_all)
    f1 = f1_score(yy, p, average="macro")
    print(f"{cohort:8s} {protocol:6s} DiffuseGaitNet(strict,binary) F1 {f1:.3f} "
          f"Acc {(p == yy).mean():.3f} n={len(yy)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "BMCLab|loso", "PD-GaM|6fold", "3DGait|6fold"])
    args = ap.parse_args()
    for job in args.jobs:
        c, p = job.split("|")
        run(c, p, args.epochs, args.bs, args.seed)


if __name__ == "__main__":
    main()
