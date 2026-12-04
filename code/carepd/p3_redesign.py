"""P3 重设计：独立扩散模型 + 时序 denoiser + 纯任务码条件（无 z 泄漏）。

与旧版（p3_counterfactual.py，阴性）的区别：
1. denoiser 从「MLP 直接回归 1530 维噪声」改为「1D 时序卷积 + FiLM 条件」，匹配数据结构；
2. 条件只含任务码（sev/med/feat 嵌入 + 缺失 token），彻底去掉 z —— 旧版条件里的 z
   等于把 x0 泄漏给 denoiser，导致扩散分支形同虚设（ε-MSE 卡 0.84）；
3. 训练时按 p_uncond 概率整段退化为无条件（CFG 就绪）；
4. 评估用独立训练的 med 分类器（与扩散模型无共享参数），避免自证。

验证链：先看 ε-MSE 是否显著低于 0.84 的旧基线 → 再做 SDEdit 反事实编辑 → 三项验证。
"""
import paths as _paths
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_p1 as tp1
from train_p1 import PROC, RES_DIR

DEVICE = tp1.DEVICE  # 可被 --device 覆盖

FEAT_NAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing",
              "eMoS_min", "eMoS_std", "stride_cv", "step_asym", "head_range"]


def compute_features(j):
    """与 preprocess_carepd.compute_features 一致（内联避免 smplx 依赖）。"""
    pelvis, r_ankle, l_ankle = j[:, 0], j[:, 3], j[:, 6]
    neck, head = j[:, 8], j[:, 10]
    l_wrist, r_wrist = j[:, 13], j[:, 16]
    T = len(j)
    d = np.linalg.norm(l_ankle - r_ankle, axis=1)
    peaks = []
    for i in range(1, T - 1):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > 0.02:
            if not peaks or i - peaks[-1] >= 8:
                peaks.append(i)
    peaks = np.array(peaks, dtype=int)
    if len(peaks) >= 2:
        step_time = np.diff(peaks) / 30.0
        cadence = 60.0 / max(np.mean(step_time), 1e-3)
        step_len = np.abs(np.diff(l_ankle[peaks, 2] - r_ankle[peaks, 2]))
        step_width = np.abs(l_ankle[peaks, 0] - r_ankle[peaks, 0])
        step_len_m = float(np.mean(step_len)); step_w_m = float(np.mean(step_width))
        speed = float(abs(pelvis[-1, 2] - pelvis[0, 2]) / max((T - 1) / 30.0, 1e-3))
        step_asym = float(np.mean(np.abs(step_len)) / max(step_len_m + 1e-6, 1e-6))
        step_t_m = float(np.mean(step_time))
        step_len_s = float(np.std(step_len)); step_w_s = float(np.std(step_width))
    else:
        cadence = step_len_m = step_len_s = step_w_m = step_w_s = 0.0
        step_t_m = speed = step_asym = 0.0
    foot_lift = float(np.mean([np.ptp(l_ankle[:, 1]), np.ptp(r_ankle[:, 1])]))
    stoop = float(np.mean(pelvis[:, 2] - neck[:, 2]))
    arm_swing = float(np.mean([np.ptp(l_wrist[:, 2] - pelvis[:, 2]),
                               np.ptp(r_wrist[:, 2] - pelvis[:, 2])]))
    leg_len = max(float(np.mean(np.linalg.norm(pelvis - l_ankle, axis=1))), 0.5)
    vel = np.gradient(pelvis, axis=0) * 30.0
    xcom = pelvis + vel / np.sqrt(9.81 / leg_len)
    margin = np.minimum(np.abs(xcom[:, 0] - l_ankle[:, 0]),
                        np.abs(xcom[:, 0] - r_ankle[:, 0])) * -1.0
    return np.array([cadence, step_len_m, step_len_s, step_w_m, step_w_s, step_t_m,
                     speed, foot_lift, stoop, arm_swing, float(np.min(margin)),
                     float(np.std(margin)),
                     float(np.std(np.diff(pelvis[:, 2])) /
                           (np.mean(np.abs(np.diff(pelvis[:, 2]))) + 1e-6)),
                     step_asym, float(np.ptp(head[:, 1]))], dtype=np.float32)


class CondEncoder(nn.Module):
    """任务码 → 条件向量。缺失 token 与 train_p1 一致（sev 4 / med 2 / feat 缺失）。"""
    def __init__(self):
        super().__init__()
        self.sev_emb = nn.Embedding(5, 16)
        self.med_emb = nn.Embedding(3, 8)
        self.feat_proj = nn.Linear(15, 16)
        self.missing_feat = nn.Parameter(torch.zeros(16))
        self.fuse = nn.Sequential(nn.Linear(40, 64), nn.SiLU(), nn.Linear(64, 64))

    def forward(self, sev, med, feat):
        B = sev.size(0)
        sev_e = self.sev_emb(sev)
        med_e = self.med_emb(med)
        miss = self.missing_feat.unsqueeze(0).expand(B, -1)
        feat_e = torch.where(feat.abs().sum(-1, keepdim=True) > 0,
                             self.feat_proj(feat), miss)
        return self.fuse(torch.cat([sev_e, med_e, feat_e], dim=-1))


class TemporalDenoiser(nn.Module):
    """1D 时序卷积 + FiLM 条件。输入 [B,30,51]，输出 ε [B,30,51]。"""
    def __init__(self, n_dim=51, cond_dim=64, ch=192):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_proj = nn.Linear(n_dim, ch)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 5, padding=2) for _ in range(4)])
        self.films = nn.ModuleList([nn.Linear(cond_dim + 64, ch * 2) for _ in range(4)])
        self.out = nn.Linear(ch, n_dim)

    def t_emb(self, t):
        half = 16
        freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
        ang = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, x, t, cond):
        te = self.t_mlp(self.t_emb(t))
        c = torch.cat([cond, te], dim=-1)
        h = self.in_proj(x).permute(0, 2, 1)  # [B,ch,30]
        for blk, film in zip(self.blocks, self.films):
            sc, sh = film(c).chunk(2, dim=-1)
            h = h * (1 + sc.unsqueeze(-1)) + sh.unsqueeze(-1)
            h = F.silu(blk(h))
        return self.out(h.permute(0, 2, 1))


class MedClassifier(nn.Module):
    """独立 med 分类器（与扩散模型无共享参数），评估生成样本用。"""
    def __init__(self, n_dim=51, ch=128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(n_dim, ch, 5, padding=2), nn.SiLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(ch, 2)

    def forward(self, x):
        return self.head(self.trunk(x.permute(0, 2, 1)).squeeze(-1))


@torch.no_grad()
def sdedit_cfg(model, ce, x0, s_in, m_target_in, f_in, w, t_jump, n_steps, seed):
    """SDEdit + CFG。cond 全部由任务码构造（z-free）。"""
    torch.manual_seed(seed)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = 1 - betas
    ab = alphas.cumprod(0)
    idx = torch.linspace(0, t_jump, n_steps).long()
    ab_tj = ab[t_jump]
    x = ab_tj.sqrt() * x0 + (1 - ab_tj).sqrt() * torch.randn_like(x0)
    B = x.size(0)
    zeros_f = torch.zeros(B, 15, device=DEVICE)
    cond_c = ce(s_in, m_target_in, f_in)
    cond_u = ce(torch.full_like(s_in, 4), torch.full_like(m_target_in, 2), zeros_f)
    for i in range(len(idx) - 1, -1, -1):
        t_i = idx[i]
        ab_t = ab[t_i]
        tt = torch.full((B,), float(t_i), device=DEVICE)
        eps_u = model(x, tt, cond_u)
        eps_c = model(x, tt, cond_c)
        eps = eps_u + w * (eps_c - eps_u)
        x0_hat = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
        x0_hat = x0_hat.clamp(-4, 4)
        if i > 0:
            ab_prev = ab[idx[i - 1]]
            x = ab_prev.sqrt() * x0_hat + (1 - ab_prev).sqrt() * torch.randn_like(x)
        else:
            x = x0_hat
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-uncond", type=float, default=0.2)
    ap.add_argument("--t-jump", type=int, default=400)
    ap.add_argument("--cfg-w", type=float, default=3.0)
    ap.add_argument("--n-per-subject", type=int, default=8)
    ap.add_argument("--device", default=None,
                    help="覆盖运行设备，如 cpu（GPU cuDNN 异常时使用）")
    args = ap.parse_args()
    global DEVICE
    if args.device:
        DEVICE = args.device
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    d = np.load(os.path.join(PROC, "BMCLab.npz"))
    joints, sev, med, feat, subj = (d["joints"], d["severity"], d["medication"],
                                    d["feat"], d["subject"])
    folds = pickle.load(open(os.path.join(
        str(_paths.FOLD),
        "BMCLab_fixed.pkl"), "rb"))[1]
    tr = np.isin(subj, np.array(folds["train"], dtype=str))
    flat = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs
    Xr = torch.tensor(X[tr], dtype=torch.float32, device=DEVICE)      # [N,1530]
    Xr3 = Xr.reshape(-1, 30, 51)
    Sr = torch.tensor(sev[tr], dtype=torch.long, device=DEVICE)
    Mr = torch.tensor(med[tr], dtype=torch.long, device=DEVICE)
    Fr = torch.tensor(Fn[tr], dtype=torch.float32, device=DEVICE)
    med_valid = Mr >= 0

    ce = CondEncoder().to(DEVICE)
    model = TemporalDenoiser().to(DEVICE)
    opt = torch.optim.AdamW(list(model.parameters()) + list(ce.parameters()),
                            lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    N = Xr3.size(0)
    print(f"训练窗口 {N}")

    for ep in range(args.epochs):
        model.train(); ce.train()
        perm = torch.randperm(N, device=DEVICE)
        tot, cnt = 0.0, 0
        for b0 in range(0, N, args.bs):
            bidx = perm[b0:b0 + args.bs]
            xb, sb, mb, fb = Xr3[bidx], Sr[bidx], Mr[bidx], Fr[bidx]
            # teacher 条件 + p_uncond 整段退化（CFG 就绪）
            if args.p_uncond > 0:
                drop = torch.rand(xb.size(0), device=DEVICE) < args.p_uncond
                sb = torch.where(drop, torch.full_like(sb, 4), sb)
                mb = torch.where(drop, torch.full_like(mb, 2), mb)
                fb = torch.where(drop.unsqueeze(-1), torch.zeros_like(fb), fb)
            cond = ce(sb, mb, fb)
            t = torch.randint(0, 1000, (xb.size(0),), device=DEVICE)
            noise = torch.randn_like(xb)
            at = alphas[t].view(-1, 1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            l_d = F.mse_loss(model(xt, t, cond), noise)
            opt.zero_grad()
            l_d.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(ce.parameters()), 1.0)
            opt.step()
            tot += l_d.item() * xb.size(0); cnt += xb.size(0)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"ep {ep+1}/{args.epochs} denoiser eps-MSE {tot/cnt:.4f}", flush=True)

    # 各 t 桶的 ε-MSE（训练集内评估）
    model.eval(); ce.eval()
    with torch.no_grad():
        per_t = {}
        for b0 in range(0, N, 256):
            bidx = slice(b0, b0 + 256)
            xb, sb, mb, fb = Xr3[bidx], Sr[bidx], Mr[bidx], Fr[bidx]
            cond = ce(sb, mb, fb)
            for t0 in (100, 300, 500, 700, 900):
                t = torch.full((xb.size(0),), t0, device=DEVICE)
                noise = torch.randn_like(xb)
                at = alphas[t].view(-1, 1, 1)
                xt = at.sqrt() * xb + (1 - at).sqrt() * noise
                e = F.mse_loss(model(xt, t, cond), noise, reduction="none").mean(dim=(1, 2))
                per_t.setdefault(t0, []).extend(e.cpu().tolist())
    print("分桶 ε-MSE:", {t: round(float(np.mean(v)), 4) for t, v in sorted(per_t.items())})

    # 独立 med 分类器
    clf = MedClassifier().to(DEVICE)
    optc = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(30):
        clf.train()
        perm = torch.randperm(N, device=DEVICE)
        for b0 in range(0, N, args.bs):
            bidx = perm[b0:b0 + args.bs]
            if not med_valid[bidx].any():
                continue
            keep = med_valid[bidx]
            logit = clf(Xr3[bidx][keep])
            optc.zero_grad()
            F.cross_entropy(logit, Mr[bidx][keep]).backward()
            optc.step()
    clf.eval()
    with torch.no_grad():
        acc = ((clf(Xr3[med_valid]).argmax(-1) == Mr[med_valid]).float().mean().item())
    print(f"独立 med 分类器：真实窗级 Acc {acc:.3f}")

    # ---- SDEdit 反事实编辑 ----
    rng = np.random.default_rng(args.seed)
    pool = []
    for s in np.unique(subj[tr]):
        idx = np.where(tr & (subj == s))[0]
        off_idx, on_idx = idx[med[idx] == 1], idx[med[idx] == 0]
        if len(off_idx) == 0 or len(on_idx) == 0:
            continue
        pool += [(i, 1) for i in rng.choice(off_idx, min(args.n_per_subject, len(off_idx)), replace=False)]
        pool += [(i, 0) for i in rng.choice(on_idx, min(args.n_per_subject, len(on_idx)), replace=False)]
    print(f"编辑池：{len(pool)} 个窗口")

    gen_feat = {0: [], 1: []}; clf_pred = {0: [], 1: []}
    stats = []
    B = 32
    for b0 in range(0, len(pool), B):
        chunk = pool[b0:b0 + B]
        idxs = np.array([i for i, _ in chunk])
        s_in = torch.where(torch.tensor(sev[idxs]) >= 0, torch.tensor(sev[idxs]),
                           torch.full((len(idxs),), 4)).to(DEVICE)
        f_in = torch.tensor(Fn[idxs], dtype=torch.float32, device=DEVICE)
        x0 = torch.tensor(X[idxs], dtype=torch.float32, device=DEVICE).reshape(-1, 30, 51)
        for m_target in (0, 1):
            m_in = torch.full((len(idxs),), m_target, dtype=torch.long, device=DEVICE)
            xg = sdedit_cfg(model, ce, x0, s_in, m_in, f_in, args.cfg_w,
                            args.t_jump, 250, args.seed + m_target)
            stats.append((float(xg.std()), float(torch.isfinite(xg).float().mean())))
            with torch.no_grad():
                clf_pred[m_target].append(clf(xg).argmax(-1).cpu().numpy())
            jg = xg.cpu().numpy().reshape(-1, 30, 17, 3) * js.reshape(30, 17, 3) + jm.reshape(30, 17, 3)
            jg = jg - jg[:, 0:1, :]
            for w_ in jg:
                gen_feat[m_target].append(compute_features(np.asarray(w_, dtype=np.float32)))
    gen_feat = {m: np.stack(v) for m, v in gen_feat.items()}
    clf_pred = {m: np.concatenate(v) for m, v in clf_pred.items()}
    st = np.array(stats)
    print(f"编辑样本检查: std {st[:,0].mean():.3f}±{st[:,0].std():.3f}, "
          f"有限值比例 {st[:,1].mean():.4f}（真实训练窗 std≈1）")

    acc_edit = (np.mean(clf_pred[1] == 1) + np.mean(clf_pred[0] == 0)) / 2
    print(f"自分类一致性（独立分类器）：编辑 OFF 判 OFF {np.mean(clf_pred[1]==1):.3f}，"
          f"编辑 ON 判 ON {np.mean(clf_pred[0]==0):.3f}，均值 {acc_edit:.3f}")

    real_off, real_on = [], []
    for s in np.unique(subj[tr]):
        idx = np.where(tr & (subj == s))[0]
        if len(np.unique(med[idx])) < 2:
            continue
        real_off.append(feat[idx][med[idx] == 1].mean(0))
        real_on.append(feat[idx][med[idx] == 0].mean(0))
    real_d = np.stack(real_off).mean(0) - np.stack(real_on).mean(0)
    gen_d = gen_feat[1].mean(0) - gen_feat[0].mean(0)
    n_valid, agree = 0, 0
    print("\n逐特征方向对比（真实 OFF−ON vs 编辑 OFF−ON，std 尺度）")
    for j, name in enumerate(FEAT_NAMES):
        sd = feat[:, j].std() + 1e-8
        rd, gd = real_d[j] / sd, gen_d[j] / sd
        if np.isnan(gd):
            print(f"  {name:14s} real={rd:+.3f} gen=nan"); continue
        n_valid += 1
        same = np.sign(rd) == np.sign(gd) and abs(rd) > 0.05
        agree += same
        print(f"  {name:14s} real={rd:+.3f} gen={gd:+.3f} {'一致' if same else '不一致'}")
    print(f"方向一致：{agree}/{n_valid}（|real|>0.05）")
    print(f"ON/OFF 编辑特征组间平均绝对差 = {np.nanmean(np.abs(gen_d)):.4f}（std 尺度）")


if __name__ == "__main__":
    main()
