# -*- coding: utf-8 -*-
"""MixSTE 基线（自包含实现，架构对齐 CVPR 2022 MixSTE2）：
交替的 spatial Transformer（关节间）与 temporal Transformer（帧间），全局池化 + 线性头。
去掉 timm/einops 依赖，仅用 torch；权重从头训练，与 MotionAGFormer 对照同预算、同划分、同窗级口径。
参考实现：https://github.com/JinluZhang1126/MixSTE  common/model_cross.py : MixSTE2
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnBlock(nn.Module):
    def __init__(self, dim, n_heads=4, mlp_ratio=2.):
        super().__init__()
        self.n = n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.n, C // self.n)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(C // self.n), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class MixSTE(nn.Module):
    """输入 [B,30,17,3]，输出严重度/服药/特征 logits。embed_dim_ratio=通道维，temporal 维=17*ratio。"""
    def __init__(self, n_frames=30, n_joints=17, in_chans=3, ratio=32, depth=2,
                 n_heads=4, n_cls=4, n_feat=15):
        super().__init__()
        d = ratio
        self.spatial_embed = nn.Linear(in_chans, d)
        self.spatial_pos = nn.Parameter(torch.zeros(1, n_joints, d))
        self.temporal_pos = nn.Parameter(torch.zeros(1, n_frames, d))
        self.st_blocks = nn.ModuleList([AttnBlock(d, n_heads) for _ in range(depth)])
        self.tt_blocks = nn.ModuleList([AttnBlock(d, n_heads) for _ in range(depth)])
        self.st_norm = nn.LayerNorm(d)
        self.tt_norm = nn.LayerNorm(d)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.sev = nn.Linear(d, n_cls)
        self.med = nn.Linear(d, 1)
        self.feat = nn.Linear(d, n_feat)

    def forward(self, x):
        B, T, J, C = x.shape
        d = self.spatial_pos.size(-1)
        # spatial: 每帧内关节注意力 [B*T, J, d]
        h = self.spatial_embed(x).reshape(B * T, J, d) + self.spatial_pos
        for blk in self.st_blocks:
            h = blk(h)
        h = self.st_norm(h).reshape(B, T, J, d)
        # temporal: 每关节内帧注意力 [B*J, T, d]
        h = h.permute(0, 2, 1, 3).reshape(B * J, T, d) + self.temporal_pos
        for blk in self.tt_blocks:
            h = blk(h)
        h = self.tt_norm(h).reshape(B, J, T, d)
        h = h.mean(dim=(1, 2))  # [B, d]
        return self.sev(h), self.med(h).squeeze(-1), self.feat(h)
