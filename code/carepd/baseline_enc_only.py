# -*- coding: utf-8 -*-
"""决定性对照：与本文完全相同的 MultiTaskDiffusion 架构，仅去掉扩散去噪损失（纯监督版）。
若纯监督版也到 0.99，则高精度来自编码器+多任务条件机制而非扩散；若掉到 0.5，则扩散目标确实是关键。"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import fold_file, PROC, DEVICE, metrics_sev, MultiTaskDiffusion


def run(cohort, protocol, epochs, seed):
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
                sl = model.sev_head(z); ml = model.med_head(z).squeeze(-1); fl = model.feat_head(z)
                loss = (F.cross_entropy(sl, sb) + F.binary_cross_entropy_with_logits(ml.float(), mb.float())
                        + F.smooth_l1_loss(fl, fb))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                idx = te_idx[b0:b0 + 128]
                z = model.encoder(X[idx].reshape(len(idx), 30, 17, 3))
                ps.append(model.sev_head(z).argmax(-1).cpu().numpy())
                ys.append(sev[idx]); sjs.append(subj[idx])
    y = np.concatenate(ys); p = np.concatenate(ps)
    m = metrics_sev(y, p)
    print(f"{cohort:8s} {protocol:6s} enc_only_supervised sev win F1 {m['f1']:.3f} acc {m['acc']:.3f} κ {m['kappa']:.3f}",
          flush=True)


def main():
    for cohort, proto in (("BMCLab", "6fold"), ("PD-GaM", "6fold")):
        run(cohort, proto, 50, 0)


if __name__ == "__main__":
    main()
