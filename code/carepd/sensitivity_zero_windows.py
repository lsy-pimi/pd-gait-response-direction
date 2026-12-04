# -*- coding: utf-8 -*-
"""敏感性分析：特征管线中有大量窗口因不足两步而记为 0（speed / stride_cv 恒为 0）。
本脚本比较"保留零值窗口"（主分析口径）与"仅用可计算窗口"两种口径下
方向权重、SRM、检出率与受试者内 AUC 的变化。
"""
import sys, pickle, numpy as np
sys.path.insert(0, ".")
import p5_treatment_axis as P5
from train_p1 import FOLD_DIR
from train_p2 import FIXED
from scipy import stats
from sklearn.metrics import roc_auc_score

d = np.load(r"../../data/CARE-PD/processed/BMCLab.npz", allow_pickle=True)
feat, med, subj, sev, walk = d["feat"], d["medication"], d["subject"], d["severity"], d["walk"]
split = pickle.load(open(f"{FOLD_DIR}/{FIXED['BMCLab']}", "rb"))[1]
tr_sub = set(str(s) for s in split["train"])
tr = np.array([s in tr_sub for s in subj])


def build(valid_mask, tag):
    mu = feat[tr & valid_mask].mean(0)
    sigma = feat[tr & valid_mask].std(0) + 1e-5
    Fn = (feat - mu) / sigma
    deltas = []
    for s in tr_sub:
        idx = np.where(tr & valid_mask & (subj == s))[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if len(on) and len(off):
            deltas.append(Fn[on].mean(0) - Fn[off].mean(0))
    D = np.stack(deltas)
    w = D.mean(0)
    w = w / np.linalg.norm(w)
    sc = Fn @ w
    seg = {}
    for s in np.unique(subj):
        for st in (0, 1):
            idx = np.where(valid_mask & (subj == s) & (med == st))[0]
            if len(idx):
                wl = walk[idx]
                seg[(s, st)] = np.array([sc[idx][wl == k].mean() for k in np.unique(wl)])
    pairs = [(s, seg[(s, 0)].mean() - seg[(s, 1)].mean())
             for s in np.unique(subj) if (s, 0) in seg and (s, 1) in seg]
    dz = np.array([p[1] for p in pairs])
    ups = []
    for s, _ in pairs:
        i = np.where(subj == s)[0]
        ry, mi = sev[i], med[i]
        ups.append(stats.mode(ry[mi == 0], keepdims=False).mode
                   - stats.mode(ry[mi == 1], keepdims=False).mode)
    du = np.array(ups)
    aucs = []
    for s, _ in pairs:
        i = np.where(valid_mask & (subj == s))[0]
        on, off = i[med[i] == 0], i[med[i] == 1]
        if len(on) and len(off):
            aucs.append(roc_auc_score(np.r_[np.ones(len(on)), np.zeros(len(off))],
                                      np.r_[sc[on], sc[off]]))
    print(f"[{tag}] 可用窗口 {valid_mask.mean():.1%} | 推导配对 {len(deltas)} 评测 {len(dz)} | "
          f"SRM_dir={dz.mean() / dz.std(ddof=1):.3f} 检出={np.mean(dz > 0):.3f} "
          f"AUC={np.mean(aucs):.3f} | 量表 SRM={du.mean() / du.std(ddof=1):.3f}")
    order = np.argsort(-np.abs(w))
    print("   前 6 位: " + ", ".join(f"{P5.FEAT_NAMES[j]}:{w[j]:+.2f}" for j in order[:6]))
    print("   个体 Δ·w 为正比例: %.1f%%" % (100 * (D @ w > 0).mean()))
    return w


w_all = build(np.ones(len(feat), bool), "主口径（零值窗口保留）")
w_val = build(feat[:, 0] > 0, "敏感性（仅可计算窗口）")
print("\ncos(主口径, 敏感口径) = %.3f" % float(w_all @ w_val))
