# -*- coding: utf-8 -*-
"""二分类严重度（≥2 为阳）的基线对照：随机森林 + 确定性深度编码器。

与 task_def_experiment.py 的 binary 配置完全同口径（同 fold、同 tr 过滤、
同 uncond 评估），仅替换为基线模型，用于判断模型相对多数类/基线的净增益。

用法：
  python binary_baseline.py --cohort BMCLab --method rf --seed 0
"""
import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_p1 import fold_file, PROC, DEVICE


def run(cohort, method, seed, epochs=50):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev0, feat, subj = d["joints"], d["severity"], d["feat"], d["subject"]
    y = np.where(sev0 >= 2, 1, sev0).astype(int)
    with open(fold_file(cohort, "6fold"), "rb") as f:
        folds = pickle.load(f)
    flat = int(np.prod(joints.shape[1:]))
    preds, gts, subjs = [], [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0)
        js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        Ftr, Fte = (feat - fm) / fs, (feat - fm) / fs
        idx = np.where(tr)[0]; te_idx = np.where(te)[0]
        if method == "rf":
            m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
            m.fit(Ftr[idx], y[idx]); p = m.predict(Fte[te_idx])
        else:
            raise ValueError(method)
        valid = y[te_idx] >= 0
        preds.extend(p[valid].tolist()); gts.extend(y[te_idx][valid].tolist())
        subjs.extend(subj[te_idx][valid].tolist())
    yv, pv, sv = np.array(gts), np.array(preds), np.array(subjs)
    sy, sp = [], []
    for s in np.unique(sv):
        m = sv == s
        sy.append(int(np.bincount(yv[m]).argmax()))
        sp.append(int(np.bincount(pv[m]).argmax()))
    print(f"RESULT {cohort} 6fold binary {method} seed{seed} | "
          f"window F1={f1_score(yv,pv):.4f} acc={accuracy_score(yv,pv):.4f} "
          f"k={cohen_kappa_score(yv,pv):.4f} | "
          f"subject F1={f1_score(sy,sp):.4f} acc={accuracy_score(sy,sp):.4f} "
          f"k={cohen_kappa_score(sy,sp):.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="BMCLab")
    ap.add_argument("--method", default="rf", choices=["rf"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.cohort, a.method, a.seed)
