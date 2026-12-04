# -*- coding: utf-8 -*-
"""重切 PD-GaM 到主协议窗口（WIN=30, HOP=15），输出 processed/PD-GaM.npz。

理由：processed/ 仅有 PD-GaM_win90.npz（为对接官方 MotionBERT 的 90 帧协议而生成）；
而 train_p1.py 的 xdim=1530 与 fold_file("PD-GaM") 都对应 30 帧主协议，
缺失 PD-GaM.npz 时基线行无法复现。
"""
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

pc.WIN, pc.HOP = 30, 15
print(f"=== PD-GaM: WIN={pc.WIN} HOP={pc.HOP} dev={dev} ===", flush=True)
pc.process_cohort("PD-GaM", dev)

d = np.load(os.path.join(pc.OUT_DIR, "PD-GaM.npz"))
print("windows", len(d["joints"]), "shape", d["joints"].shape)
print("severity", np.bincount(d["severity"][d["severity"] >= 0], minlength=4))
print("subjects", len(np.unique(d["subject"])))
print("ALL DONE", flush=True)
