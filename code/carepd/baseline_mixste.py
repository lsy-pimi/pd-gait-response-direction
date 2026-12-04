# -*- coding: utf-8 -*-
"""MixSTE 基线训练/评估：与 MotionAGFormer 完全一致的协议（官方折、50ep、窗级）。
三队列严重度 + BMCLab 服药；ratio=32/depth=2 约 2.5M 参数。"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import fold_file, PROC, DEVICE, metrics_sev, metrics_med
from mixste_model import MixSTE


def run(cohort, protocol, task, epochs, seed):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    flat = int(np.prod(joints.shape[1:]))
    ys, ps, sjs = [], [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        X3 = X.reshape(len(joints), 30, 17, 3)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        n_cls = int(sev[sev >= 0].max()) + 1
        model = MixSTE(ratio=64, depth=4, n_cls=n_cls).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        tr_idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), 64):
                idx = perm[b0:b0 + 64]
                xb = X3[idx]
                sl, ml, fl = model(xb)
                sb = torch.tensor(sev[idx], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[idx], dtype=torch.long, device=DEVICE)
                loss = (F.cross_entropy(sl, sb) + F.binary_cross_entropy_with_logits(ml.float(), mb.float())
                        + F.smooth_l1_loss(fl, Fn[idx]))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                idx = te_idx[b0:b0 + 128]
                sl, ml, fl = model(X3[idx])
                ps.append(sl.argmax(-1).cpu().numpy())
                ys.append(sev[idx]); sjs.append(subj[idx])
    y = np.concatenate(ys); p = np.concatenate(ps)
    m = metrics_sev(y, p)
    print(f"{cohort:8s} {protocol:6s} {task:3s} MixSTE sev win F1 {m['f1']:.3f} "
          f"acc {m['acc']:.3f} κ {m['kappa']:.3f}", flush=True)
    return m


def main():
    jobs = [("BMCLab", "6fold", "sev"), ("PD-GaM", "6fold", "sev"),
            ("3DGait", "6fold", "sev"), ("BMCLab", "loso", "sev")]
    for c, p, t in jobs:
        run(c, p, t, 50, 0)


if __name__ == "__main__":
    main()
