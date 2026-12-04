# -*- coding: utf-8 -*-
"""重建主协议窗口数据（WIN=30, HOP=15）：BMCLab / 3DGait。

背景：processed/ 中 BMCLab 只剩 win15/45/60/90 等变体，缺主协议 BMCLab.npz；
3DGait 只有 win90。表 I/II/III 的重跑都需要主协议文件。

用法：python regen_main_windows.py [cohort ...]
"""
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
pc.WIN, pc.HOP = 30, 15

cohorts = sys.argv[1:] or ["BMCLab", "3DGait"]
for c in cohorts:
    dst = os.path.join(pc.OUT_DIR, f"{c}.npz")
    if os.path.exists(dst):
        print(f"skip {c}: {dst} exists", flush=True)
        continue
    print(f"=== {c}: WIN={pc.WIN} HOP={pc.HOP} ===", flush=True)
    pc.process_cohort(c, dev)
    d = np.load(dst)
    print(f"  {c}: windows={len(d['joints'])} subjects={len(np.unique(d['subject']))} "
          f"sev={np.bincount(d['severity'][d['severity'] >= 0], minlength=4).tolist()}", flush=True)
print("ALL DONE", flush=True)
