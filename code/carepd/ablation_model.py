# -*- coding: utf-8 -*-
"""表 III 消融变体模型：在 MultiTaskDiffusion 基础上参数化结构/条件/骨干。

所有变体保持「三个判别头只读 z、条件经 l_diff 反传塑造 z」的核心机制；
默认参数完全等价于原 MultiTaskDiffusion（已用 seed0 数值验证）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_p1 import PositionalEncoding, Denoiser


class AblationEncoder(nn.Module):
    """Transformer 编码器（可配 d/layers/heads）或 TCN 骨干。"""
    def __init__(self, d=64, layers=2, heads=4, backbone="transformer", T=30):
        super().__init__()
        self.backbone = backbone
        self.T = T
        if backbone == "transformer":
            self.joint_emb = nn.Linear(3, d)
            self.spatial = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, d * 2, dropout=0.1, batch_first=True), layers)
            self.temporal_pos = PositionalEncoding(d, max(64, T + 4))
            self.temporal = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, d * 2, dropout=0.1, batch_first=True), layers)
        elif backbone == "tcn":
            ch = d * 3  # 同参数量近似：TCN 通道放大
            self.embed = nn.Sequential(nn.Linear(51, ch), nn.SiLU())
            self.convs = nn.Sequential(
                nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU(),
                nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU(),
                nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU())
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.out_dim = ch
        else:
            raise ValueError(backbone)
        self.d = d

    def forward(self, x):
        B = x.size(0)
        if self.backbone == "transformer":
            h = self.joint_emb(x).reshape(B * self.T, 17, -1)
            h = self.spatial(h).mean(dim=1).reshape(B, self.T, -1)
            h = self.temporal(self.temporal_pos(h))
            return h.mean(dim=1)
        else:
            xf = x.reshape(B, self.T, 51)
            h = self.convs(self.embed(xf).permute(0, 2, 1))
            return self.pool(h).squeeze(-1)


class AblationModel(nn.Module):
    def __init__(self, xdim=1530, d=64, layers=2, heads=4, backbone="transformer", T=30,
                 n_sev=4, n_feat=15, sev_onehot=False, diff_steps=1000):
        super().__init__()
        self.T = T
        self.encoder = AblationEncoder(d, layers, heads, backbone, T)
        zd = self.encoder.out_dim if backbone == "tcn" else d
        self.zd = zd
        self.sev_head = nn.Linear(zd, n_sev)
        self.med_head = nn.Linear(zd, 1)
        self.feat_head = nn.Linear(zd, n_feat)
        if sev_onehot:
            # 固定 one-hot：sev 5 维(4类+MISSING)，med 3 维(2类+MISSING)
            self.register_buffer("sev_emb_w", torch.eye(n_sev + 1))
            self.register_buffer("med_emb_w", torch.eye(3))
            sev_dim, med_dim = n_sev + 1, 3
        else:
            self.sev_emb = nn.Embedding(n_sev + 1, 24)
            self.med_emb = nn.Embedding(3, 8)
            sev_dim, med_dim = 24, 8
        self.sev_onehot = sev_onehot
        self.feat_proj = nn.Linear(n_feat, 16)
        self.missing_feat = nn.Parameter(torch.zeros(16))
        self.cdim = zd + sev_dim + med_dim + 16
        self.fuse = nn.Sequential(nn.Linear(self.cdim, zd), nn.SiLU(), nn.Linear(zd, zd))
        self.denoiser = Denoiser(xdim, zd)
        self.diff_steps = diff_steps
        # DDIM 采样相关 beta 表按 diff_steps 生成（仅影响生成，不影响判别）
        betas = torch.linspace(1e-4, 0.02, diff_steps)
        self.register_buffer("alphas", (1 - betas).cumprod(0))

    def condition(self, z, sev, med, feat, p_drop=0.1, training=False,
                  cond_active=(True, True, True), p_uncond=0.0, no_cond=False):
        B, dev = z.size(0), z.device
        if no_cond:
            return torch.zeros(B, self.zd, device=dev)
        if self.sev_onehot:
            sev_miss = self.sev_emb_w[4].expand(B, -1)
            med_miss = self.med_emb_w[2].expand(B, -1)
        else:
            sev_miss = self.sev_emb.weight[4].expand(B, -1)
            med_miss = self.med_emb.weight[2].expand(B, -1)
        feat_miss = self.missing_feat.expand(B, -1)
        sev_e = self.sev_emb_w[sev] if self.sev_onehot else self.sev_emb(sev)
        med_e = self.med_emb_w[med] if self.sev_onehot else self.med_emb(med)
        feat_e = torch.where(feat.abs().sum(-1, keepdim=True) > 0,
                             self.feat_proj(feat), feat_miss)
        if not cond_active[0]: sev_e = sev_miss
        if not cond_active[1]: med_e = med_miss
        if not cond_active[2]: feat_e = feat_miss
        if training:
            if p_uncond > 0:
                mask = (torch.rand(B, 1, device=dev) < p_uncond)
                sev_e = torch.where(mask, sev_miss, sev_e)
                med_e = torch.where(mask, med_miss, med_e)
                feat_e = torch.where(mask, feat_miss, feat_e)
            if p_drop > 0:
                for i, miss in enumerate((sev_miss, med_miss, feat_miss)):
                    m = (torch.rand(B, 1, device=dev) < p_drop)
                    if i == 0: sev_e = torch.where(m, miss, sev_e)
                    elif i == 1: med_e = torch.where(m, miss, med_e)
                    else: feat_e = torch.where(m, miss, feat_e)
        return self.fuse(torch.cat([z, sev_e, med_e, feat_e], dim=-1))

    def forward(self, x, sev, med, feat, p_drop=0.1, cond_active=(True, True, True),
                p_uncond=0.0, no_cond=False, eval_mode=False):
        B = x.size(0)
        z = self.encoder(x.reshape(B, self.T, 17, 3))
        sl = self.sev_head(z); ml = self.med_head(z).squeeze(-1); fl = self.feat_head(z)
        if eval_mode:
            c_sev = torch.full((B,), 4, dtype=torch.long, device=z.device)
            c_med = torch.full((B,), 2, dtype=torch.long, device=z.device)
            c_feat = torch.zeros_like(feat)
        else:
            c_sev, c_med, c_feat = sev, med, feat
        cond = self.condition(z, c_sev, c_med, c_feat, p_drop, self.training,
                              cond_active, p_uncond, no_cond)
        return sl, ml, fl, cond
