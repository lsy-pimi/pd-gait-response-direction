# -*- coding: utf-8 -*-
"""用不同窗长/步长重切 BMCLab，输出 data/CARE-PD/processed/BMCLab_{win15,win45,win60,stride30}.npz"""
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc

VARIANTS = [
    ("win15", 15, 15),
    ("win45", 45, 15),
    ("win60", 60, 15),
    ("stride30", 30, 30),  # 无重叠
]

torch.manual_seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
for name, win, hop in VARIANTS:
    pc.WIN, pc.HOP = win, hop
    print(f"\n=== {name}: WIN={win} HOP={hop} ===", flush=True)
    pc.process_cohort("BMCLab", dev)
    src = os.path.join(pc.OUT_DIR, "BMCLab.npz")
    dst = os.path.join(pc.OUT_DIR, f"BMCLab_{name}.npz")
    import shutil
    shutil.move(src, dst)
    d = np.load(dst)
    print(f"  saved {dst} windows={len(d['joints'])} shape={d['joints'].shape}", flush=True)
print("ALL DONE", flush=True)
