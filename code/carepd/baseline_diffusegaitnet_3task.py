# -*- coding: utf-8 -*-
"""DiffuseGaitNet 三任务适配版（DiffuseGaitNet-adapted）。

保留原方法机制（IEEE TNSRE 2025, Algorithm 1）：
  DDPM T=1000 线性 beta 1e-4→0.02, ε-prediction, CFG p_uncond=0.2 w=0.9, DDIM 50 步；
  条件 = 严重度类别 y + 15 维临床特征 f；类别均匀采样，f 从训练受试者同类样本抽取；
  生成合成窗加入训练集，训练分类器。

适配（对齐本文三任务与数据集）：
  - 严重度二分类 0/1+ → 原始 0~3 四分类（BMCLab 实测 0/1/2，head 仍为 4 类，与主表口径一致）。
  - 分类器输出头由单个二分类 logits 改为共享 encoder + 三头：
      sev head: 4 类；med head: 1 logit（OFF=1 阳性）；feat head: 15 维回归。
  - 合成样本带 y_syn / f_syn 标签，可监督 sev 与 feat 头；
    原方法无服药条件，合成样本不带 med 标签 → med 头只用真实样本监督（能力边界，须在表注说明）。
  - 训练预算统一 50ep；严格协议：所有归一化统计量与生成条件只用训练受试者，无 f_test 泄漏。
  - 窗级指标与主表一致：sev Acc/macro-F1/κ，med Acc/F1(pos=1)/κ，feat MAE/ρ（z-score 空间）。

差异边界：不去改扩散条件词表（不加服药码/缺失标记/任务级 CFG），否则即变成本文方法，基线失去意义。
"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_p1 import (fold_file, PROC, DEVICE, metrics_sev, metrics_med, metrics_feat)

T, J, D_IN = 30, 17, 17 * 3
N_SEV = 4
N_FEAT = 15


class CondDenoiser(nn.Module):
    """原论文条件去噪 Transformer：时间/关节 token + 条件 cross-attn（此处以加和注入）。"""
    def __init__(self, d=64, depth=3, heads=4, n_feat=N_FEAT, n_cls=N_SEV):
        super().__init__()
        self.embed = nn.Linear(D_IN, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.t_emb = nn.Linear(1, d)
        self.c_emb = nn.Linear(n_cls, d)
        self.f_emb = nn.Linear(n_feat, d)
        layers = [nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.1,
                                             batch_first=True, norm_first=True)
                  for _ in range(depth)]
        self.tr = nn.TransformerEncoder(layers[0], num_layers=len(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, D_IN))

    def forward(self, x, t, y, f, drop_cond=False):
        B = x.size(0)
        h = self.embed(x) + self.pos
        te = self.t_emb(t.float().unsqueeze(-1) / 1000.0).unsqueeze(1)
        oh = F.one_hot(y.long(), N_SEV).float()
        ce = self.c_emb(oh).unsqueeze(1)
        fe = self.f_emb(f).unsqueeze(1)
        h = h + te if drop_cond else h + te + ce + fe
        return self.head(self.norm(self.tr(h)))


class Clf3Task(nn.Module):
    """Algorithm 1 的 encoder-only Transformer 分类器，输出头扩展为三任务。"""
    def __init__(self, d=64, depth=4, heads=4):
        super().__init__()
        self.embed = nn.Linear(D_IN, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        layers = [nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.1, batch_first=True)
                  for _ in range(depth)]
        self.tr = nn.TransformerEncoder(layers[0], num_layers=len(layers), enable_nested_tensor=False)
        pooled_dim = d
        self.sev_head = nn.Linear(pooled_dim, N_SEV)
        self.med_head = nn.Linear(pooled_dim, 1)
        self.feat_head = nn.Linear(pooled_dim, N_FEAT)

    def forward(self, x):
        h = self.tr(self.embed(x) + self.pos)
        z = h.max(dim=1).values
        return self.sev_head(z), self.med_head(z), self.feat_head(z)


def make_betas(device, steps=1000):
    b = torch.linspace(1e-4, 0.02, steps, device=device)
    a = (1 - b).cumprod(0)
    return b, a


def mk3d(X, idx):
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
            pred = model(xt, t, yb, fb, drop_cond=bool(drop.all().item()))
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


def train_classifier(Xr, sr, mr, fr, Xs, ss, fs_, epochs, bs, device, w_feat=0.5):
    """真实样本监督三头；合成样本只监督 sev / feat（无 med 标签）。"""
    model = Clf3Task().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xall = torch.cat([Xr, Xs])
    Sall = torch.cat([sr, ss]).long()
    Fall = torch.cat([fr, fs_]).float()
    # 合成样本没有服药标签：med loss 的 mask 只对真实样本置 1
    med_valid = torch.cat([torch.ones(len(Xr), device=device, dtype=torch.bool),
                           torch.zeros(len(Xs), device=device, dtype=torch.bool)])
    med_true = torch.cat([mr.float(), torch.zeros(len(Xs), device=device)])
    idx_all = np.arange(len(Xall))
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(idx_all)
        total = 0.0
        for b0 in range(0, len(perm), bs):
            ids = torch.as_tensor(perm[b0:b0 + bs], device=device)
            sl, ml, fl = model(Xall[ids])
            l_sev = F.cross_entropy(sl, Sall[ids])
            l_feat = F.smooth_l1_loss(fl, Fall[ids])
            mv = med_valid[ids]
            l_med = (F.binary_cross_entropy_with_logits(ml[mv].view(-1), med_true[ids][mv])
                     if mv.any() else torch.tensor(0.0, device=device))
            loss = l_sev + l_med + w_feat * l_feat
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += loss.item()
    return model


def run(cohort, protocol, epochs, bs, seed, n_syn_factor=0.5, out_dir=None):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    folds = pickle.load(open(fold_file(cohort, protocol), "rb"))
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    flat = int(np.prod(joints.shape[1:]))
    preds = {"sev": [], "med": [], "feat": []}
    gts = {"sev": [], "med": [], "feat": []}
    subj_out = []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        # 严格：归一化统计量只用训练折
        jm = joints[tr].reshape(-1, flat).mean(0)
        js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js,
                         dtype=torch.float32, device=DEVICE)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        tr_idx = np.where(tr)[0]; te_idx = np.where(te)[0]
        # 训练扩散（条件只用训练受试者）
        den = train_denoiser(X, torch.tensor(sev, device=DEVICE), Fn, epochs, bs, DEVICE)
        # 生成：类别均匀采样（仅训练折实际出现的类别），f 从训练同类样本抽取（无 f_test）
        n_syn = min(int(len(tr_idx) * n_syn_factor), 2000)
        classes = np.unique(sev[tr_idx])
        ys_np = np.random.choice(classes, size=n_syn, replace=True)
        ys = torch.tensor(ys_np, device=DEVICE)
        f_pool = []
        for cls in classes:
            pool = Fn[torch.as_tensor(tr_idx[sev[tr_idx] == cls], device=DEVICE)]
            sel_n = int((ys_np == cls).sum())
            sel = pool[torch.randint(0, len(pool), (sel_n,))] if sel_n > 0 else pool[:0]
            f_pool.append(sel)
        fsyn = torch.cat(f_pool)[torch.randperm(n_syn, device=DEVICE)]
        Xsyn = ddim_sample(den, ys, fsyn, n_syn, DEVICE)
        # 训练三任务分类器（合成样本只带 sev/feat 标签）
        clf = train_classifier(
            mk3d(X, tr_idx),
            torch.tensor(sev[tr_idx], device=DEVICE),
            torch.tensor(med[tr_idx], device=DEVICE),
            Fn[torch.as_tensor(tr_idx, device=DEVICE)],
            Xsyn, ys, fsyn, epochs, bs, DEVICE)
        clf.eval()
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 256):
                ids = te_idx[b0:b0 + 256]
                sl, ml, fl = clf(mk3d(X, ids))
                preds["sev"].append(sl.argmax(-1).cpu().numpy())
                preds["med"].append((ml.view(-1) > 0).cpu().numpy())
                preds["feat"].append(fl.cpu().numpy())
                gts["sev"].append(sev[ids])
                gts["med"].append(med[ids])
                gts["feat"].append(Fn[torch.as_tensor(ids, device=DEVICE)].cpu().numpy())
                subj_out.append(subj[ids])
    P = {k: np.concatenate(v) for k, v in preds.items()}
    G = {k: np.concatenate(v) for k, v in gts.items()}
    S = np.concatenate(subj_out)
    res = {
        "sev": metrics_sev(G["sev"], P["sev"]),
        "med": metrics_med(G["med"], P["med"]),
        "feat": metrics_feat(G["feat"], P["feat"]),
        "n": len(G["sev"]),
    }
    print(f"{cohort:8s} {protocol:6s} DiffuseGaitNet-adapted 3task "
          f"sev Acc/F1/k={res['sev']['acc']:.3f}/{res['sev']['f1']:.3f}/{res['sev']['kappa']:.3f} "
          f"med Acc/F1/k={res['med']['acc']:.3f}/{res['med']['f1']:.3f}/{res['med']['kappa']:.3f} "
          f"feat MAE/rho={res['feat']['mae']:.3f}/{res['feat']['rho']:.3f} n={res['n']}", flush=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"diffusegaitnet_3task_{cohort}_{protocol}_seed{seed}.npz")
        np.savez(out, **{f"pred_{k}": v for k, v in P.items()},
                 **{f"gt_{k}": v for k, v in G.items()}, subject=S,
                 **{f"metric_{t}_{m}": v for t, mv in res.items() if isinstance(mv, dict) for m, v in mv.items()})
        print(f"  saved {out}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "BMCLab|loso"])
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    for job in args.jobs:
        c, p = job.split("|")
        run(c, p, args.epochs, args.bs, args.seed, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
