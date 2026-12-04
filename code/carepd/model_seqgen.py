# -*- coding: utf-8 -*-
"""v2 编码器：z 保留时间结构。

与 v1（train_p1.SharedEncoder）的唯一区别：
  v1: h [B,T,d] --mean(1)--> 单个 d 维 token（分类与生成共用）
  v2: h [B,T,d] --mean(1)--> z_pool 给三个分类头（与 v1 完全一致，动力学信息需求相同）
                --flatten--> c_gen 给扩散条件（保留帧序，生成端不再只拿到一个池化描述子）

这样分类口径不变（可与 0.581 的 ord 基线直接比），生成端获得逐帧通道。
"""
import torch
import torch.nn as nn

from train_p1 import PositionalEncoding


class SeqEncoder(nn.Module):
    def __init__(self, d=64, layers=2):
        super().__init__()
        self.joint_emb = nn.Linear(3, d)
        self.spatial = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)
        self.temporal_pos = PositionalEncoding(d, 64)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)

    def forward(self, x):
        """x [B,T,J,3] → h [B,T,d]（不池化）"""
        B, T, J, _ = x.shape
        h = self.joint_emb(x).reshape(B * T, J, -1)
        h = self.spatial(h).mean(dim=1).reshape(B, T, -1)
        return self.temporal(self.temporal_pos(h))


class FiLMBlock(nn.Module):
    """时间维残差块：cond+t 以 FiLM 注入，保留帧间局部结构。"""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x, s, b):
        h = self.act(self.conv1(x))
        h = h * (1 + s[:, :, None]) + b[:, :, None]
        return self.act(x + self.conv2(h))


class ConvDenoiser(nn.Module):
    """x [B, T*51] 视作 [B, 51, T] 的时序信号；51 = 17 关节 × 3 坐标。"""

    def __init__(self, T=30, F=51, ch=256, cdim=128, nblocks=3):
        super().__init__()
        self.T, self.F = T, F
        self.t_lin = nn.Linear(1, 32)
        self.emb = nn.Sequential(nn.Linear(cdim + 32, ch * 2), nn.SiLU(), nn.Linear(ch * 2, ch * 2))
        self.inp = nn.Conv1d(F, ch, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMBlock(ch) for _ in range(nblocks)])
        self.out = nn.Conv1d(ch, F, 3, padding=1)

    def forward(self, x, t, cond, cf=None):
        B = x.size(0)
        h = x.reshape(B, self.T, self.F).transpose(1, 2)          # [B,F,T]
        te = self.t_lin((t.float() / 1000.0).unsqueeze(-1))
        s, b = self.emb(torch.cat([cond, te], dim=-1)).chunk(2, dim=-1)
        h = self.inp(h)
        if cf is not None:                                       # 逐帧条件：保留身份的逐帧细节
            h = h + cf.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, s, b)
        return self.out(h).transpose(1, 2).reshape(B, -1)


class SeqGenModel(nn.Module):
    """分类头读池化 z_pool；扩散条件读序列投影 c_gen。"""

    def __init__(self, xdim=1530, d=64, cdim=128, gen_dim=192, n_sev=4, n_feat=15, T=30):
        super().__init__()
        self.T = T
        self.encoder = SeqEncoder(d)
        self.sev_head = nn.Linear(d, n_sev)
        self.med_head = nn.Linear(d, 1)
        self.feat_head = nn.Linear(d, n_feat)
        # 序列 → 生成条件 token：bias=False 保证 h 置零时条件为真零
        self.seq_proj = nn.Linear(T * d, gen_dim, bias=False)
        self.sev_emb = nn.Embedding(n_sev + 1, 24)
        self.med_emb = nn.Embedding(3, 8)
        self.feat_proj = nn.Linear(n_feat, 16)
        self.missing_feat = nn.Parameter(torch.zeros(16))
        self.fuse = nn.Sequential(nn.Linear(gen_dim + 24 + 8 + 16, cdim), nn.SiLU(),
                                  nn.Linear(cdim, cdim))
        self.denoiser = nn.Sequential(
            nn.Linear(xdim + cdim + 32, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, xdim),
        )
        self.den_kind = "mlp"
        self.conv = ConvDenoiser(T=T, F=51, ch=256, cdim=cdim)
        self.frame_proj = nn.Linear(d, 256, bias=False)   # h [B,T,d] → 逐帧条件 [B,T,256]
        self.t_emb = nn.Linear(1, 32)
        self.p_zdrop = 0.0
        self.p_uncond = 0.0
        self.pred = "eps"          # eps | v | x0

    def ab(self, t, device):
        betas = torch.linspace(1e-4, 0.02, 1000, device=device)
        return torch.cumprod(1 - betas, 0)[t.long()].view(-1, 1)

    def predict(self, x_t, t, cond):
        """返回 (x0_hat, eps_hat)；按 self.pred 的参数化换算，供采样与诊断共用。"""
        out = self.denoise(x_t, t, cond)
        a = self.ab(t, x_t.device)
        sa, sna = a.sqrt(), (1 - a).sqrt()
        if self.pred == "eps":
            return (x_t - sna * out) / sa, out
        if self.pred == "v":
            return sa * x_t - sna * out, sa * out + sna * x_t
        return out, (x_t - sa * out) / sna.clamp(min=1e-3)

    def target(self, x0, t, noise):
        """按 self.pred 返回训练回归目标。"""
        a = self.ab(t, x0.device)
        sa, sna = a.sqrt(), (1 - a).sqrt()
        if self.pred == "eps":
            return noise
        if self.pred == "v":
            return sa * noise - sna * x0
        return x0

    # ---------- 条件 ----------
    def condition(self, h, sev, med, feat, p_drop=0.1, training=False,
                  active=(True, True, True), p_uncond=0.0):
        B = h.size(0)
        dev = h.device
        if training and getattr(self, "p_zdrop", 0.0) > 0:
            keep = (torch.rand(B, 1, 1, device=dev) >= self.p_zdrop).float()
            h = h * keep                                   # 整条序列一起置零
        c_gen = self.seq_proj(h.reshape(B, -1))
        sev_miss = self.sev_emb.weight[4].expand(B, -1)
        med_miss = self.med_emb.weight[2].expand(B, -1)
        feat_miss = self.missing_feat.expand(B, -1)
        sev_e, med_e = self.sev_emb(sev), self.med_emb(med)
        feat_e = torch.where(feat.abs().sum(-1, keepdim=True) > 0,
                             self.feat_proj(feat), feat_miss)
        if not active[0]:
            sev_e = sev_miss
        if not active[1]:
            med_e = med_miss
        if not active[2]:
            feat_e = feat_miss
        if training:
            if getattr(self, "p_uncond", 0.0) > 0:
                m = (torch.rand(B, 1, device=dev) < self.p_uncond)
                sev_e = torch.where(m, sev_miss, sev_e)
                med_e = torch.where(m, med_miss, med_e)
                feat_e = torch.where(m, feat_miss, feat_e)
            if p_drop > 0:
                for i, miss in enumerate((sev_miss, med_miss, feat_miss)):
                    m = (torch.rand(B, 1, device=dev) < p_drop)
                    if i == 0:
                        sev_e = torch.where(m, miss, sev_e)
                    elif i == 1:
                        med_e = torch.where(m, miss, med_e)
                    else:
                        feat_e = torch.where(m, miss, feat_e)
        c = self.fuse(torch.cat([c_gen, sev_e, med_e, feat_e], dim=-1))
        cf = self.frame_proj(h) if self.den_kind == "conv" else None
        return c, cf

    def denoise(self, x, t, pack):
        c, cf = pack if isinstance(pack, tuple) else (pack, None)
        if self.den_kind == "conv":
            return self.conv(x, t, c, cf)
        te = self.t_emb(t.unsqueeze(-1).float() / 1000.0)
        return self.denoiser(torch.cat([x, c, te], dim=-1))

    # ---------- 前向 ----------
    def encode(self, x):
        h = self.encoder(x.reshape(x.size(0), self.T, 17, 3))
        return h, h.mean(1)

    def forward(self, x, sev, med, feat, p_drop=0.1, active=(True, True, True),
                cond_mode="teacher", ord_head=False):
        B = x.size(0)
        h, z_pool = self.encode(x)
        self.last_h = h
        if ord_head:
            thr = self.sev_head(z_pool)
            self.last_thr = thr
            sl = ord_logprobs(thr)
        else:
            sl = self.sev_head(z_pool)
        med_logit = self.med_head(z_pool).squeeze(-1)
        feat_pred = self.feat_head(z_pool)
        if cond_mode == "teacher":
            c_sev, c_med, c_feat = sev, med, feat
        else:
            c_sev = torch.full((B,), 4, dtype=torch.long, device=x.device)
            c_med = torch.full((B,), 2, dtype=torch.long, device=x.device)
            c_feat = torch.zeros_like(feat)
        cond = self.condition(h, c_sev, c_med, c_feat, p_drop,
                              training=self.training, active=active,
                              p_uncond=getattr(self, "p_uncond", 0.0))
        return sl, med_logit, feat_pred, cond

def ord_logprobs(thr):
    """CORAL：3 个累积阈值 → 4 类 log 概率（q 必须递减）。"""
    q = torch.cummin(torch.sigmoid(thr), dim=1).values
    p = torch.stack([1 - q[:, 0], q[:, 0] - q[:, 1],
                     q[:, 1] - q[:, 2], q[:, 2]], dim=1).clamp_min(1e-7)
    return torch.log(p)


def coral_loss(thr, target):
    K = thr.size(1)
    tg = (target.unsqueeze(1) > torch.arange(K, device=thr.device).unsqueeze(0)).float()
    return torch.nn.functional.binary_cross_entropy_with_logits(thr, tg)
