# -*- coding: utf-8 -*-
"""编码器合理性检查 + y 朝向对比。

1) 主体可识别性：若 8704 维表示连 23 个受试者都分不开，说明表示/投影有问题。
2) y_down 两种约定下的 6 折严重度 macro-F1。
"""
import os
import pickle
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

from pretrained_encoder import (MotionBERTEncoder, time_average, project_2d,
                                normalize_2d, OFFICIAL_ROOT)
from train_p1 import PROC, DEVICE, metrics_sev, fold_file

CKPT = os.path.join(OFFICIAL_ROOT, "assets", "Pretrained_checkpoints", "motionbert", "motionbert.bin")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")
cohort = "BMCLab"
d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
j = d["joints"].astype(np.float32)
sev, subj = d["severity"], d["subject"]
with open(fold_file(cohort, "6fold"), "rb") as f:
    folds = pickle.load(f)

enc = MotionBERTEncoder(CKPT, device=DEVICE)


def extract(az, y_down):
    outs = []
    for b0 in range(0, len(j), 32):
        xb = j[b0:b0 + 32]
        p2 = normalize_2d(project_2d(xb, az, y_down))
        conf = np.ones((*p2.shape[:3], 1), dtype=np.float32)
        x = torch.from_numpy(np.concatenate([p2, conf], -1)).to(DEVICE)
        outs.append(time_average(enc.net(x, return_rep=True)).cpu().numpy())
    return np.concatenate(outs)


def probe(X, tr, te, ncls, epochs=30, lr=1e-4, focal=True, seed=0):
    torch.manual_seed(seed)
    Xtr = torch.tensor(X[tr], dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(sev[tr], dtype=torch.long, device=DEVICE)
    Xte = torch.tensor(X[te], dtype=torch.float32, device=DEVICE)
    head = nn.Linear(X.shape[1], ncls).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEVICE)
        head.train()
        for b0 in range(0, len(perm), 128):
            idx = perm[b0:b0 + 128]
            logit = head(Xtr[idx])
            if focal:
                ce = F.cross_entropy(logit, ytr[idx], reduction="none")
                loss = ((1 - torch.exp(-ce)) ** 2 * ce).mean()
            else:
                w = torch.bincount(ytr[idx], minlength=ncls).float()
                w = w.sum() / (ncls * w.clamp(min=1))
                loss = F.cross_entropy(logit, ytr[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        p = head(Xte).argmax(-1).cpu().numpy()
    return f1_score(sev[te], p, average="macro", zero_division=0), p


ncls = int(sev.max()) + 1
for y_down in (False, True):
    for az in (0, 45):
        X = extract(az, y_down)
        # 主体识别（全数据，5 折随机划分）
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(X))
        accs = []
        for fold in range(5):
            te = np.zeros(len(X), bool)
            te[idx[fold::5]] = True
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(C=1e-2, max_iter=3000, multi_class="multinomial"))
            clf.fit(X[~te], subj[~te])
            accs.append(accuracy_score(subj[te], clf.predict(X[te])))
        f1s = []
        for k in sorted(folds):
            tr = np.isin(subj, np.array(folds[k]["train"], dtype=str))
            te = np.isin(subj, np.array(folds[k]["eval"], dtype=str))
            if tr.sum() < 10 or te.sum() < 1:
                continue
            f1, _ = probe(X, tr, te, ncls, focal=(az == 45))
            f1s.append(f1)
        print(f"az={az:3d} y_down={int(y_down)} | subject-ID acc={np.mean(accs):.3f} | "
              f"6fold macroF1={np.mean(f1s):.3f} ({', '.join('%.3f' % v for v in f1s)})", flush=True)
