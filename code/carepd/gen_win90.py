# -*- coding: utf-8 -*-
"""重切 90 帧 / 步长 45 的窗口，供官方预训练编码器（MotionBERT, source_seq_len=90）使用。

输出 data/CARE-PD/processed/{cohort}_win90.npz，字段与 {cohort}.npz 一致。
"""
import os
import sys
import shutil
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc

COHORTS = sys.argv[1:] or ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD"]

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
pc.WIN, pc.HOP = 90, 45
for c in COHORTS:
    print(f"\n=== {c}: WIN=90 HOP=45 ===", flush=True)
    pc.process_cohort(c, dev)
    src = os.path.join(pc.OUT_DIR, f"{c}.npz")
    dst = os.path.join(pc.OUT_DIR, f"{c}_win90.npz")
    shutil.move(src, dst)
    d = np.load(dst)
    print(f"  saved {dst} windows={len(d['joints'])} shape={d['joints'].shape}", flush=True)
print("ALL DONE", flush=True)
