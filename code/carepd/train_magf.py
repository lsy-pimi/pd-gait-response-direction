# -*- coding: utf-8 -*-
"""MotionAGFormer 基线：官方实现（TaatiTeam/MotionAGFormer, WACV 2024）+ 线性分类头。
协议与 train_p1 完全一致：官方 6-fold / LOSO，50 epochs，窗级 + 受试者级指标。
优化器配方沿用官方（AdamW lr 5e-4, wd 0.01, lr_decay 0.99/epoch）。"""
import paths as _paths
import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn

CAREPD = str(_paths.HERE)
sys.path.insert(0, CAREPD)
sys.path.insert(0, os.path.join(CAREPD, "magf"))
from train_p1 import fold_file, PROC, metrics_sev, metrics_med
from model.MotionAGFormer import MotionAGFormer


def build_model(n_frames=30, n_layers=6, dim_feat=64):
    return MotionAGFormer(n_layers=n_layers, dim_in=3, dim_feat=dim_feat, dim_rep=512,
                          dim_out=1, num_joints=17, n_frames=n_frames)


def pooled_eval(y, p, subj, n_cls):
    win = metrics_sev(y, p) if n_cls > 2 else metrics_med(y, p)
    ys, ps = [], []
    for s in np.unique(subj):
        idx = subj == s
        ys.append(int(np.bincount(y[idx].astype(int)).argmax()))
        ps.append(int(np.bincount(p[idx].astype(int), minlength=n_cls).argmax()))
    subj_m = metrics_sev(np.array(ys), np.array(ps)) if n_cls > 2 else metrics_med(np.array(ys), np.array(ps))
    return win, subj_m


def run(cohort, protocol, task, epochs, bs, seed, device):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    label = sev if task == "sev" else med
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)

    flat = int(np.prod(joints.shape[1:]))
    ys_all, pr_all, sj_all = [], [], []
    n_folds = 0
    for fold in sorted(folds):
        split = folds[fold]
        tr = np.isin(subj, np.array(split["train"], dtype=str))
        te = np.isin(subj, np.array(split["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        n_folds += 1
        jm = joints[tr].reshape(-1, flat).mean(0)
        js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        Xn = (joints.reshape(len(joints), -1) - jm) / js
        Xr = torch.tensor(Xn.reshape(len(joints), 30, 17, 3), dtype=torch.float32, device=device)
        y = label.astype(int)
        ktr = np.zeros(len(tr), dtype=bool); ktr[tr] = label[tr] >= 0
        kte = np.zeros(len(tr), dtype=bool); kte[te] = label[te] >= 0
        n_cls = int(label[label >= 0].max()) + 1
        model = build_model().to(device)
        head = nn.Linear(512, n_cls).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                lr=5e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.99 ** e)
        tr_idx = np.where(tr & ktr)[0]
        model.train(); head.train()
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        for ep in range(epochs):
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), bs):
                bidx = perm[b0:b0 + bs]
                xb = Xr[bidx]
                rep = model(xb, return_rep=True).mean(dim=(1, 2))
                logit = head(rep)
                loss = nn.functional.cross_entropy(logit, torch.tensor(y[bidx], device=device, dtype=torch.long))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
        print(f"  {cohort} {protocol} {task} fold {fold} done", flush=True)
        model.eval(); head.eval()
        with torch.no_grad():
            te_idx = np.where(te & kte)[0]
            for b0 in range(0, len(te_idx), bs * 2):
                bidx = te_idx[b0:b0 + bs * 2]
                rep = model(Xr[bidx], return_rep=True).mean(dim=(1, 2))
                pr = head(rep).argmax(-1).cpu().numpy()
                ys_all.append(y[bidx]); pr_all.append(pr); sj_all.append(subj[bidx])
    y = np.concatenate(ys_all); p = np.concatenate(pr_all); s = np.concatenate(sj_all)
    n_cls = int(y.max()) + 1
    win, subj_m = pooled_eval(y, p, s, n_cls)
    print(f"{cohort:8s} {protocol:6s} {task:3s} folds={n_folds}  win Acc {win['acc']:.3f} F1 {win['f1']:.3f} "
          f"k {win['kappa']:.3f} | subj Acc {subj_m['acc']:.3f} F1 {subj_m['f1']:.3f} k {subj_m['kappa']:.3f}",
          flush=True)
    return dict(win=win, subj=subj_m, folds=n_folds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="+",
                    default=["BMCLab|6fold|sev", "BMCLab|6fold|med", "3DGait|6fold|sev",
                             "BMCLab|loso|sev", "BMCLab|loso|med", "PD-GaM|6fold|sev"])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for job in args.jobs:
        cohort, proto, task = job.split("|")
        r = run(cohort, proto, task, args.epochs, args.bs, args.seed, device)
        rows.append((cohort, proto, task, r))
    print("\n=== MotionAGFormer 基线汇总（窗级） ===")
    print("| Cohort | Protocol | Task | Acc | F1 | kappa |")
    print("|---|---|---|---:|---:|---:|")
    for cohort, proto, task, r in rows:
        w = r["win"]
        print(f"| {cohort} | {proto} | {task} | {w['acc']:.3f} | {w['f1']:.3f} | {w['kappa']:.3f} |")


if __name__ == "__main__":
    main()
