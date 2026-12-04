# -*- coding: utf-8 -*-
"""P5b: 冻结模型跨队列纯推理（方法学对照，区别于 P4 的池化再训练 + 按队列归一化）。

协议（严格遵循 PD-GaitState 的 frozen-instrument 思想）：
  1) 源队列：BMCLab 官方 fixed train 受试者；训练 50ep 三任务扩散模型；
  2) 冻结：joint/feature 缩放统计量、模型权重全部固定，后续只用推理，不重训、不重标定、不用目标队列数据；
  3) 目标队列：PD-GaM / 3DGait / T-SDU-PD / E-LC 的官方 fixed eval 受试者，纯推理。
与 P4 base（per-cohort 归一化 + 池化训练）比较，分离「transductive 归一化」带来的增益。
"""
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
from train_p1 import (MultiTaskDiffusion, metrics_sev, metrics_feat,
                      PROC, FOLD_DIR, DEVICE)

COHORTS = ["PD-GaM", "3DGait", "T-SDU-PD", "E-LC"]
FIXED = {"BMCLab": "BMCLab_fixed.pkl", "PD-GaM": "PD-GaM_authors_fixed.pkl",
         "3DGait": "3DGait_authors_fixed.pkl", "T-SDU-PD": "T-SDU-PD_authors_fixed.pkl",
         "E-LC": "E-LC_authors_fixed.pkl"}


def load(cohort):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    return dict(j=d["joints"], s=d["severity"], m=d["medication"],
                f=d["feat"], subj=np.array([f"{cohort}:{s}" for s in d["subject"]]))


def fixed_eval_ids(cohort):
    path = os.path.join(FOLD_DIR, FIXED[cohort])
    if not os.path.isfile(path):
        return None
    split = pickle.load(open(path, "rb"))[1]
    return set(f"{cohort}:{s}" for s in split["eval"])


def eval_window(model, Xt, St, Ft, idx):
    model.eval()
    ps, pf = [], []
    with torch.no_grad():
        for i in idx:
            ds = torch.tensor([4], device=DEVICE)
            dm = torch.tensor([2], device=DEVICE)
            df = torch.zeros(1, Ft.shape[1], device=DEVICE)
            sl, ml, fl, _ = model(Xt[i:i + 1].to(DEVICE), ds, dm, df, p_drop=0,
                                  active=(True, True, True), cond_mode="uncond")
            ps.append(sl.argmax(-1).item())
            pf.append(fl.cpu().numpy()[0])
    return np.array(ps), np.stack(pf)


def train_source(epochs, bs, seed):
    d = load("BMCLab")
    split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
    tr = set(f"BMCLab:{s}" for s in split["train"])
    tr_mask = np.array([s in tr for s in d["subj"]])
    flat = int(np.prod(d["j"].shape[1:]))
    jm = d["j"][tr_mask].reshape(-1, flat).mean(0)
    js = d["j"][tr_mask].reshape(-1, flat).std(0) + 1e-5
    fm = d["f"][tr_mask].mean(0); fs = d["f"][tr_mask].std(0) + 1e-5
    X = (d["j"].reshape(len(d["j"]), -1) - jm) / js
    Fn = (d["f"] - fm) / fs

    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(d["s"], dtype=torch.long),
                       torch.tensor(d["m"], dtype=torch.long),
                       torch.tensor(Fn, dtype=torch.float32))
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    idx = np.where(tr_mask)[0]
    print(f"[源训练] BMCLab train {len(idx)} 窗口, {epochs} epochs, 冻结缩放与权重", flush=True)
    for ep in range(epochs):
        model.train()
        order = np.random.permutation(idx)
        for b0 in range(0, len(order), bs):
            sel = torch.tensor(order[b0:b0 + bs], dtype=torch.long)
            xb = torch.tensor(X, dtype=torch.float32)[sel]
            sb = torch.tensor(d["s"], dtype=torch.long)[sel]
            mb = torch.tensor(d["m"], dtype=torch.long)[sel]
            fb = torch.tensor(Fn, dtype=torch.float32)[sel]
            xb, sb, mb, fb = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE)
            s_in = torch.where(sb >= 0, sb, torch.full_like(sb, 4))
            m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
            f_in = torch.zeros_like(fb); vf = fb.abs().sum(-1) > 0; f_in[vf] = fb[vf]
            sl, ml, fl, cond = model(xb, s_in, m_in, f_in, p_drop=0.1,
                                     active=(True, True, True), cond_mode="teacher")
            t = torch.randint(0, 1000, (xb.size(0),), device=DEVICE)
            noise = torch.randn_like(xb); at = alphas[t].view(-1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            l_diff = F.mse_loss(model.denoiser(xt, t, cond), noise)
            sv, mv = sb >= 0, mb >= 0
            l_sev = F.cross_entropy(sl[sv], sb[sv]) if sv.any() else 0.0
            l_med = (F.binary_cross_entropy_with_logits(ml[mv].float(), mb[mv].float())
                     if mv.any() else 0.0)
            l_feat = F.smooth_l1_loss(fl[vf], fb[vf]) if vf.any() else 0.0
            loss = l_diff + l_sev + l_med + 0.5 * l_feat
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (ep + 1) % 10 == 0:
            print(f"  ep {ep+1}/{epochs}", flush=True)
    model.eval()
    return model, jm, js, fm, fs


def eval_frozen(model, jm, js, fm, fs, cohort, mode):
    d = load(cohort)
    flat = int(np.prod(d["j"].shape[1:]))
    # 冻结：始终用源队列统计量；transductive：用目标队列自身统计量
    if mode == "frozen":
        jm0, js0, fm0, fs0 = jm, js, fm, fs
    else:
        jm0 = d["j"].reshape(-1, flat).mean(0); js0 = d["j"].reshape(-1, flat).std(0) + 1e-5
        fm0 = d["f"].mean(0); fs0 = d["f"].std(0) + 1e-5
    X = torch.tensor((d["j"].reshape(len(d["j"]), -1) - jm0) / js0, dtype=torch.float32, device=DEVICE)
    Fn = torch.tensor((d["f"] - fm0) / fs0, dtype=torch.float32, device=DEVICE)
    ids = fixed_eval_ids(cohort)
    te = np.array([s in ids for s in d["subj"]]) if ids else np.ones(len(d["subj"]), bool)
    if (d["s"][te] >= 0).sum() < 5:
        return None
    keep = np.where(te & (d["s"] >= 0))[0]
    ps, pf = eval_window(model, X, d["s"], Fn, keep)
    y = d["s"][keep]
    msev = metrics_sev(y, ps)
    mfeat = metrics_feat(d["f"][keep], pf)
    return msev, mfeat, len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, jm, js, fm, fs = train_source(args.epochs, args.bs, args.seed)
    print("\n=== P5b 冻结模型跨队列纯推理（源：BMCLab official train）===")
    print("| Cohort | Mode | Sev F1 | Sev κ | Feat MAE | Feat ρ |")
    print("|---|---|---:|---:|---:|---:|")
    for c in COHORTS:
        for mode in ("frozen", "per_cohort"):
            r = eval_frozen(model, jm, js, fm, fs, c, mode)
            if r is None:
                print(f"| {c} | {mode} | n/a | — | — | — |")
                continue
            ms, mf, n = r
            print(f"| {c} | {mode} | {ms['f1']:.3f} | {ms['kappa']:.3f} | {mf['mae']:.3f} | {mf['rho']:.3f} |")
            print(f"  [{c} {mode}] n={n} sev F1 {ms['f1']:.3f} κ {ms['kappa']:.3f} "
                  f"| feat MAE {mf['mae']:.3f} ρ {mf['rho']:.3f}", flush=True)


if __name__ == "__main__":
    main()
