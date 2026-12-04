# -*- coding: utf-8 -*-
"""核查：窗口起点与 HOP、trans 的前进轴、关节与 trans 轴对齐。"""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc
from train_p1 import PROC

raw = pickle.load(open(os.path.join(pc.DATA, "Canonicalized_SMPL_pickles", "BMCLab_canonical.pkl"), "rb"))
d = np.load(os.path.join(PROC, "BMCLab.npz"), allow_pickle=True)
subj, walk, joints, feat = d["subject"], d["walk"], d["joints"], d["feat"]

# 1) HOP 判定：取 6 条 walk，比较窗口数与 (L-30)//HOP+1
checked = 0
for sid in sorted(raw):
    for wid in sorted(raw[sid]):
        rec = raw[sid][wid]
        n_npz = int(((subj == str(sid)) & (walk == str(wid))).sum())
        pose, trans = pc.resample_pose(np.asarray(rec["pose"], np.float32), np.asarray(rec["trans"], np.float32), int(rec["fps"]))
        L = len(pose)
        c10 = (L - 30) // 10 + 1 if L >= 30 else 0
        c15 = (L - 30) // 15 + 1 if L >= 30 else 0
        print(sid, wid, "L30fps=", L, "npz=", n_npz, "HOP10=", c10, "HOP15=", c15)
        checked += 1
        if checked >= 8:
            break
    if checked >= 8:
        break

# 2) 前进轴：在可计算窗口中，踝相对骨盆各轴的极差均值
m = feat[:, 0] > 0
rng = {ax: [] for ax in range(3)}
for i in np.where(m)[0][:300]:
    j = joints[i]
    for ax in range(3):
        rng[ax].append(np.ptp(j[:, 3, ax] - j[:, 0, ax]))
print("ankle(rel. pelvis) range per axis:", {ax: float(np.mean(v)) for ax, v in rng.items()})

# 3) trans 轴：一条 walk 的 trans 各轴行程
rec = raw["SUB01"] if "SUB01" in raw else raw[next(iter(raw))]
wid = next(iter(rec)); pose, trans = pc.resample_pose(np.asarray(rec[wid]["pose"], np.float32), np.asarray(rec[wid]["trans"], np.float32), int(rec[wid]["fps"]))
print("trans path per axis:", np.ptp(trans, axis=0).tolist(), "len", len(trans))
