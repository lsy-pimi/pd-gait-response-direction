# -*- coding: utf-8 -*-
"""诊断：CARE-PD 关节坐标轴朝向，决定哪个轴是行进方向。"""
import numpy as np, os
from train_p1 import PROC
d = np.load(os.path.join(PROC, "BMCLab_win90.npz"))
j = d["joints"]  # [N,90,17,3]
print("shape", j.shape)
print("global mean per axis", j.mean(axis=(0,1,2).__getitem__(slice(None))))
# 各轴的离散度：行进方向位移最大
for ax, name in enumerate("xyz"):
    v = j[..., ax]
    print(f"{name}: std={v.std():.4f} range={v.max()-v.min():.4f} "
          f"per-win std(mean)={v.std(axis=(1,2)).mean():.4f}")
# 骨盆与脚踝的相对位置（z 应表示前向）
print("pelvis(0) ankle(6) diff mean:", (j[:, :, 6] - j[:, :, 0]).mean(axis=(0,1)))
print("subject 0 window displacement over time (first 5 frames, pelvis):")
print(j[0, :5, 0])
