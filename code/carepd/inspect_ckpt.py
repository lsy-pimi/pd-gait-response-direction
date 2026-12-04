# -*- coding: utf-8 -*-
"""检查官方 motionbert.bin 的键结构。"""
import torch, os, sys
from pretrained_encoder import OFFICIAL_ROOT
CKPT = os.path.join(OFFICIAL_ROOT, "assets", "Pretrained_checkpoints", "motionbert", "motionbert.bin")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
print("top keys:", list(ck.keys())[:5], "n=", len(ck))
if "model_pos" in ck:
    sd = ck["model_pos"]
    print("n params:", len(sd))
    for i, k in enumerate(list(sd.keys())[:8]):
        print(" ", k, tuple(sd[k].shape))
    for i, k in enumerate(list(sd.keys())[-4:]):
        print(" ...", k, tuple(sd[k].shape))
