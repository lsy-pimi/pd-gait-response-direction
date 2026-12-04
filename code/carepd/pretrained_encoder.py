# -*- coding: utf-8 -*-
"""官方 CARE-PD 预训练编码器封装（MotionBERT）。

要点：
- 结构与权重完全来自官方仓库 TaatiTeam/CARE-PD：configs/generate_config_motionbert.py
  的 dims（dim_feat=512, dim_rep=512, depth=5, heads=8, maxlen=243, num_joints=17,
  dim_in=3）与官方 H3.6M 预训练权重 motionbert.bin（MB_release/latest_epoch.bin）。
- 输入与官方一致：h36m 17 关节的**二维正交投影**，两个视角 backright / side_right，
  坐标按窗口 min-max 缩放到 [-1,1]，第三通道为置信度。
- 输出与官方 MotionEncoder 的 feats 一致：[B, T, 17, 512]，由上游按 valid_mask 做时间平均。

本模块只做前向，不含分类头，便于冻结后接任意下游（含三任务扩散框架）。
"""
import os
import sys
from functools import partial

import numpy as np
import torch
import torch.nn as nn

OFFICIAL_ROOT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "carepd_official", "CARE-PD-master"))
if OFFICIAL_ROOT not in sys.path:
    sys.path.insert(0, OFFICIAL_ROOT)

from model.motionbert.DSTformer import DSTformer  # noqa: E402

# 官方 configs/generate_config_motionbert.py 的取值
MB_PARAMS = dict(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5,
                 num_heads=8, mlp_ratio=2, maxlen=243, num_joints=17)
OFFICIAL_SEQ_LEN = 90          # source_seq_len
VIEWS = ("backright", "side_right")
# 视角方位角（绕竖直轴，单位度）：side_right 直视侧面，backright 侧后 45°
VIEW_AZIMUTH = {"backright": 45.0, "side_right": 0.0}


def build_motionbert(ckpt_path):
    model = DSTformer(dim_in=MB_PARAMS["dim_in"],
                      dim_out=MB_PARAMS["dim_out"],
                      dim_feat=MB_PARAMS["dim_feat"],
                      dim_rep=MB_PARAMS["dim_rep"],
                      depth=MB_PARAMS["depth"],
                      num_heads=MB_PARAMS["num_heads"],
                      mlp_ratio=MB_PARAMS["mlp_ratio"],
                      norm_layer=partial(nn.LayerNorm, eps=1e-6),
                      maxlen=MB_PARAMS["maxlen"],
                      num_joints=MB_PARAMS["num_joints"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_pos"] if "model_pos" in ckpt else ckpt
    # 官方发布权重来自 DataParallel 保存，键名带 "module." 前缀
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(missing) > 0 or len(unexpected) > 0:
        print(f"[MotionBERT] missing={len(missing)} unexpected={len(unexpected)}")
        if len(missing) > 2:
            raise RuntimeError("checkpoint 与官方结构不匹配，拒绝继续")
    return model


def project_2d(joints, azimuth_deg, y_down=True):
    """[B,T,J,3] (x 侧向, y 竖直, z 前进) -> [B,T,J,2] 正交投影。

    沿方位角旋转后取水平分量 h = x cosα + z sinα 与竖直分量 y。
    MotionBERT 的 2D 输入沿用 H3.6M 图像坐标系（y 轴朝下），故默认翻转 y。
    """
    a = np.deg2rad(azimuth_deg)
    h = joints[..., 0] * np.cos(a) + joints[..., 2] * np.sin(a)
    v = -joints[..., 1] if y_down else joints[..., 1]
    return np.stack([h, v], axis=-1)


def normalize_2d(pose2d):
    """逐窗口各向同性缩放到 [-1, 1]（对应官方 data_norm='rescaling' / crop_scale）。

    pose2d: [B,T,J,2] -> 同形状
    """
    mn = pose2d.min(axis=(1, 2), keepdims=True)
    mx = pose2d.max(axis=(1, 2), keepdims=True)
    span = np.maximum((mx - mn).max(axis=-1, keepdims=True), 1e-6)
    center = (mn + mx) / 2
    return (pose2d - center) / span


class MotionBERTEncoder(nn.Module):
    """冻结的官方 MotionBERT 编码器，返回每视角的 token 特征。

    forward(joints) -> dict(view -> [B,T,17,512])
    """

    def __init__(self, ckpt_path, seq_len=OFFICIAL_SEQ_LEN, pad_to=None, device="cuda"):
        super().__init__()
        self.net = build_motionbert(ckpt_path).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.seq_len = seq_len
        self.pad_to = pad_to or seq_len
        self.device = device

    @torch.no_grad()
    def forward_view(self, joints, view):
        """单视角前向，joints 可为 torch 或 np，返回 [B,T,17,512]。"""
        if isinstance(joints, torch.Tensor):
            arr = joints.detach().cpu().numpy()
        else:
            arr = np.asarray(joints, dtype=np.float32)
        B, T, J, _ = arr.shape
        p2 = normalize_2d(project_2d(arr, VIEW_AZIMUTH[view]))               # [B,T,J,2]
        conf = np.ones((*p2.shape[:3], 1), dtype=np.float32)
        x = np.concatenate([p2, conf], axis=-1)                              # [B,T,J,3]
        if self.pad_to > T:
            pad = np.zeros((B, self.pad_to - T, J, 3), dtype=np.float32)
            x = np.concatenate([x, pad], axis=1)
        xt = torch.from_numpy(x).to(self.device)
        return self.net(xt, return_rep=True)                                  # [B,F,J,512]

    @torch.no_grad()
    def forward(self, joints):
        """joints: torch [B,T,17,3] 或 np.ndarray，单位米，骨盆居中。"""
        return {v: self.forward_view(joints, v) for v in VIEWS}


def time_average(feat, valid_mask=None, merge_joints=False):
    """对应官方 ClassifierHead._forward_motionbert：时间维掩码平均 -> 拉平。"""
    B, F, J, C = feat.shape
    feat = feat.permute(0, 2, 3, 1)                                       # [B,J,C,F]
    if valid_mask is not None:
        m = valid_mask.unsqueeze(1).unsqueeze(1).float()
        feat = (feat * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1e-6)
    else:
        feat = feat.mean(dim=-1)
    if merge_joints:
        feat = feat.mean(dim=-2)
    return feat.reshape(B, -1)
