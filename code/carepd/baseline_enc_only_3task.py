# -*- coding: utf-8 -*-
"""干净主对照：与本文完全相同的 MultiTaskDiffusion 架构，仅去掉扩散去噪损失。

三任务评估版：原 baseline_enc_only.py 训练了 sev/med/feat 三个头，但只评估 sev。
本版补上 med / feat 的窗级评估，用于表 I「同架构去扩散」行的 8 个指标。

唯一差别 = 无扩散目标；架构、输入、划分、预算(50ep)、严格协议与本文主表一致。
"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_p1 import (fold_file, PROC, DEVICE, metrics_sev, metrics_med,
                      metrics_feat, MultiTaskDiffusion)


def run(cohort, protocol, epochs, seed, out_dir):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    flat = int(np.prod(joints.shape[1:]))
    gts = {"sev": [], "med": [], "feat": []}
    preds = {"sev": [], "med": [], "feat": []}
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0)
        js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js,
                         dtype=torch.float32, device=DEVICE)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        tr_idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), 64):
                idx = perm[b0:b0 + 64]
                xb = X[idx]
                sb = torch.tensor(sev[idx], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[idx], dtype=torch.long, device=DEVICE)
                fb = Fn[idx]
                z = model.encoder(xb.reshape(len(idx), 30, 17, 3))
                sl = model.sev_head(z)
                ml = model.med_head(z).squeeze(-1)
                fl = model.feat_head(z)
                loss = (F.cross_entropy(sl, sb)
                        + F.binary_cross_entropy_with_logits(ml.float(), mb.float())
                        + F.smooth_l1_loss(fl, fb))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                idx = te_idx[b0:b0 + 128]
                z = model.encoder(X[idx].reshape(len(idx), 30, 17, 3))
                preds["sev"].append(model.sev_head(z).argmax(-1).cpu().numpy())
                preds["med"].append((model.med_head(z).squeeze(-1) > 0).cpu().numpy())
                preds["feat"].append(model.feat_head(z).cpu().numpy())
                gts["sev"].append(sev[idx]); gts["med"].append(med[idx])
                gts["feat"].append(Fn[torch.as_tensor(idx, device=DEVICE)].cpu().numpy())
    G = {k: np.concatenate(v) for k, v in gts.items()}
    P = {k: np.concatenate(v) for k, v in preds.items()}
    res = {"sev": metrics_sev(G["sev"], P["sev"]),
           "med": metrics_med(G["med"], P["med"]),
           "feat": metrics_feat(G["feat"], P["feat"])}
    print(f"{cohort:8s} {protocol:6s} enc-only(no-diff) 3task "
          f"sev Acc/F1/k={res['sev']['acc']:.3f}/{res['sev']['f1']:.3f}/{res['sev']['kappa']:.3f} "
          f"med Acc/F1/k={res['med']['acc']:.3f}/{res['med']['f1']:.3f}/{res['med']['kappa']:.3f} "
          f"feat MAE/rho={res['feat']['mae']:.3f}/{res['feat']['rho']:.3f} n={len(G['sev'])}", flush=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"enc_only_3task_{cohort}_{protocol}_seed{seed}.npz")
        np.savez(out, **{f"pred_{k}": v for k, v in P.items()},
                 **{f"gt_{k}": v for k, v in G.items()},
                 **{f"metric_{t}_{m}": v for t, mv in res.items() for m, v in mv.items()})
        print("  saved", out, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "BMCLab|loso"])
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    for job in args.jobs:
        c, p = job.split("|")
        run(c, p, args.epochs, args.seed, args.out_dir)


if __name__ == "__main__":
    main()
