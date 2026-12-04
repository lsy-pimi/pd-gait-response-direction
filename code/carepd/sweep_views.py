# -*- coding: utf-8 -*-
"""快速选视角：固定 fold 1，比较 (方位角, y 朝向, 类别数) 的线性探针 F1。

只为确定「哪套投影约定最接近官方」，不做最终报告。
"""
import os
import pickle
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pretrained_encoder import MotionBERTEncoder, time_average, OFFICIAL_ROOT
from train_p1 import PROC, DEVICE, metrics_sev, fold_file

CKPT = os.path.join(OFFICIAL_ROOT, "assets", "Pretrained_checkpoints", "motionbert", "motionbert.bin")


def extract(enc, joints, az, y_down, bs=64):
    out = []
    for b0 in range(0, len(joints), bs):
        xb = joints[b0:b0 + bs]
        p2 = None
        from pretrained_encoder import project_2d, normalize_2d
        p2 = normalize_2d(project_2d(xb, az, y_down))
        conf = np.ones((*p2.shape[:3], 1), dtype=np.float32)
        x = torch.from_numpy(np.concatenate([p2, conf], -1)).to(DEVICE)
        out.append(time_average(enc.net(x, return_rep=True)).cpu().numpy())
    return np.concatenate(out)


def probe_once(X, y, tr, te, ncls, epochs=30, lr=1e-3):
    Xtr = torch.tensor(X[tr], dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(y[tr], dtype=torch.long, device=DEVICE)
    Xte = torch.tensor(X[te], dtype=torch.float32, device=DEVICE)
    head = nn.Linear(X.shape[1], ncls).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEVICE)
        head.train()
        for b0 in range(0, len(perm), 128):
            idx = perm[b0:b0 + 128]
            loss = F.cross_entropy(head(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        p = head(Xte).argmax(-1).cpu().numpy()
    return metrics_sev(y[te], p)


def main():
    cohort = "BMCLab"
    d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
    j = d["joints"].astype(np.float32)
    sev, subj = d["severity"], d["subject"]
    with open(fold_file(cohort, "6fold"), "rb") as f:
        folds = pickle.load(f)
    # 用 3 个 fold 的平均，降低偶然性
    tr_te = []
    for k in [1, 2, 3]:
        if k not in folds:
            continue
        tr = np.isin(subj, np.array(folds[k]["train"], dtype=str))
        te = np.isin(subj, np.array(folds[k]["eval"], dtype=str))
        if tr.sum() >= 10 and te.sum() >= 1:
            tr_te.append((tr, te))
    enc = MotionBERTEncoder(CKPT, device=DEVICE)
    ncls = int(sev.max()) + 1
    print(f"ncls={ncls}, folds={len(tr_te)}")
    for az, y_down in itertools.product([0, 45, 90], [True, False]):
        Xf = extract(enc, j, az, y_down)
        f1s = []
        for tr, te in tr_te:
            r = probe_once(Xf, sev, tr, te, ncls, epochs=20)
            f1s.append(r["f1"])
        print(f"az={az:3d} y_down={int(y_down)} | macroF1={np.mean(f1s):.3f} "
              f"({', '.join(f'{v:.3f}' for v in f1s)})", flush=True)


if __name__ == "__main__":
    main()
