# -*- coding: utf-8 -*-
"""官方预训练编码器（MotionBERT）冒烟测试：加载权重 + 前向形状/耗时。"""
import numpy as np
import torch
from pretrained_encoder import MotionBERTEncoder, time_average, OFFICIAL_ROOT
import os

CKPT = os.path.join(OFFICIAL_ROOT, "assets", "Pretrained_checkpoints", "motionbert", "motionbert.bin")

enc = MotionBERTEncoder(CKPT, device="cuda")
print("params(M): %.1f" % (sum(p.numel() for p in enc.net.parameters()) / 1e6))
x = (np.random.randn(4, 90, 17, 3).astype(np.float32) * 0.1)
t0 = __import__("time").time()
o = enc(x)
torch.cuda.synchronize()
print("forward %.3fs" % (__import__("time").time() - t0))
for v, f in o.items():
    print(v, tuple(f.shape), "mean|f|=%.4f" % float(f.abs().mean()))
print("z", tuple(time_average(o["backright"]).shape))
