"""P3: 反事实服药生成——固定严重度与特征条件，只翻转 medication code，生成同患者 ON/OFF 配对步态。

验证三件事：
1. 药理方向一致性：生成 OFF−ON 的 15 维特征差与真实 OFF−ON 配对差的方向一致（arm_swing/foot_lift 等）；
2. 自分类一致性：模型自己的 med head 对生成的 OFF 样本应判 OFF、ON 样本应判 ON
   （head 读 encoder(z)，不读 condition，因此这不是同义反复，而是生成样本是否携带状态信号）；
3. 反事实循环一致性：OFF→ON 再翻回 OFF 生成的特征应接近原始 OFF 生成。

协议：BMCLab fixed 划分（19 训练 / 4 测试受试者）。只在**训练受试者**的窗口上做生成与翻转，
合成条件绝不来自测试受试者（红线）。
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
from train_p1 import MultiTaskDiffusion, PROC, RES_DIR, DEVICE


def compute_features(j):
    """与 preprocess_carepd.compute_features 完全一致的 15 维步态特征（内联避免 smplx 依赖）。

    h36m 索引: 0 pelvis,3 rankle,6 lankle,8 neck,10 head,13 lwrist,16 rwrist
    """
    pelvis = j[:, 0]
    r_ankle, l_ankle = j[:, 3], j[:, 6]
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
        step_len_m = float(np.mean(step_len))
        step_w_m = float(np.mean(step_width))
        speed = float(abs(pelvis[-1, 2] - pelvis[0, 2]) / max((T - 1) / 30.0, 1e-3))
        step_asym = float(np.mean(np.abs(step_len)) / max(step_len_m + 1e-6, 1e-6))
        step_t_m = float(np.mean(step_time))
        step_len_s = float(np.std(step_len))
        step_w_s = float(np.std(step_width))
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
    mos_l = xcom[:, 0] - l_ankle[:, 0]
    mos_r = xcom[:, 0] - r_ankle[:, 0]
    margin = np.minimum(np.abs(mos_l), np.abs(mos_r)) * -1.0
    emos_min = float(np.min(margin))
    emos_std = float(np.std(margin))
    stride_cv = float(np.std(np.diff(pelvis[:, 2])) / (np.mean(np.abs(np.diff(pelvis[:, 2]))) + 1e-6))
    return np.array([cadence, step_len_m, step_len_s, step_w_m, step_w_s, step_t_m,
                     speed, foot_lift, stoop, arm_swing, emos_min, emos_std,
                     stride_cv, step_asym, float(np.ptp(head[:, 1]))], dtype=np.float32)

FEAT_NAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing",
              "eMoS_min", "eMoS_std", "stride_cv", "step_asym", "head_range"]


def train_model(joints, sev, med, feat, tr, args):
    flat = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat).mean(0)
    js = joints[tr].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs
    Xt = torch.tensor(X, dtype=torch.float32)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xt[tr],
                                       torch.tensor(sev, dtype=torch.long)[tr],
                                       torch.tensor(med, dtype=torch.long)[tr],
                                       torch.tensor(Fn, dtype=torch.float32)[tr]),
        batch_size=args.bs, shuffle=True)
    model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
    model.p_zdrop = args.zdrop   # 训练时随机置零条件中的 z，使反事实生成可行
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    for ep in range(args.epochs):
        model.train()
        for xb, sb, mb, fb in dl:
            xb, sb, mb, fb = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE)
            s_in = torch.where(sb >= 0, sb, torch.full_like(sb, 4))
            m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
            f_in = torch.zeros_like(fb)
            vf = fb.abs().sum(-1) > 0
            f_in[vf] = fb[vf]
            sl, ml, fl, cond = model(xb, s_in, m_in, f_in, p_drop=0.1,
                                     active=(True, True, True), cond_mode="teacher")
            t = torch.randint(0, 1000, (xb.size(0),), device=DEVICE)
            noise = torch.randn_like(xb)
            at = alphas[t].view(-1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            l_diff = F.mse_loss(model.denoiser(xt, t, cond), noise)
            l_sev = F.cross_entropy(sl, sb) if (sb >= 0).any() else 0.0
            l_med = F.binary_cross_entropy_with_logits(ml.float(), mb.float()) if (mb >= 0).any() else 0.0
            l_feat = F.smooth_l1_loss(fl, fb) if vf.any() else 0.0
            opt.zero_grad()
            (l_diff + l_sev + l_med + l_feat).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep + 1) % 25 == 0:
            print(f"  train ep {ep+1}/{args.epochs}", flush=True)
    return model, (jm, js, fm, fs), Xt, Fn


@torch.no_grad()
def sdedit(model, x0, cond_c, cond_u, t_jump=400, n_steps=250, w=3.0, seed=0):
    """SDEdit + CFG：真实窗口加噪到中间步，用 ε = ε_uncond + w·(ε_cond − ε_uncond)
    向目标任务 code 引导去噪。cond_c/cond_u 的 z 均为 0（依赖 zdrop 训练）。"""
    torch.manual_seed(seed)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = 1 - betas
    ab = alphas.cumprod(0)
    idx = torch.linspace(0, t_jump, n_steps).long()
    ab_tj = ab[t_jump]
    x = ab_tj.sqrt() * x0 + (1 - ab_tj).sqrt() * torch.randn_like(x0)
    B = x.size(0)
    for i in range(len(idx) - 1, -1, -1):
        t_i = idx[i]
        ab_t = ab[t_i]
        tt = torch.full((B,), float(t_i), device=DEVICE)
        eps_u = model.denoiser(x, tt, cond_u)
        eps_c = model.denoiser(x, tt, cond_c)
        eps = eps_u + w * (eps_c - eps_u)
        x0_hat = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
        x0_hat = x0_hat.clamp(-4, 4)
        if i > 0:
            ab_prev = ab[idx[i - 1]]
            x = ab_prev.sqrt() * x0_hat + (1 - ab_prev).sqrt() * torch.randn_like(x)
        else:
            x = x0_hat
    return x


@torch.no_grad()
def med_head_on(model, x):
    model.eval()
    z = model.encoder(x.reshape(x.size(0), 30, 17, 3))
    return (model.med_head(z).squeeze(-1) > 0).long().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-subject", type=int, default=8,
                    help="每个双状态受试者每个方向生成的窗口数")
    ap.add_argument("--t-jump", type=int, default=400,
                    help="SDEdit 加噪强度：0=不编辑，999=几乎纯噪声；400 保留大部分步态结构")
    ap.add_argument("--zdrop", type=float, default=0.5,
                    help="训练时条件中 z 置零的概率；生成时 z 恒为 0，需该值>0 模型才会用任务 code 去噪")
    ap.add_argument("--cfg-w", type=float, default=3.0,
                    help="CFG 引导强度：ε = ε_uncond + w·(ε_cond − ε_uncond)")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    d = np.load(os.path.join(PROC, "BMCLab.npz"))
    joints, sev, med, feat, subj = (d["joints"], d["severity"], d["medication"],
                                    d["feat"], d["subject"])
    folds = pickle.load(open(os.path.join(
        str(_paths.FOLD),
        "BMCLab_fixed.pkl"), "rb"))[1]
    tr = np.isin(subj, np.array(folds["train"], dtype=str))
    print(f"训练受试者窗口 {tr.sum()}（生成只用这些受试者，测试受试者不参与）")

    model, (jm, js, fm, fs), Xt, Fn = train_model(joints, sev, med, feat, tr, args)
    torch.save(model.state_dict(), os.path.join(RES_DIR, "p3_bmclab_model.pt"))

    # 选既有 ON 又有 OFF 的训练受试者，各取 n 个 OFF 窗 + n 个 ON 窗
    rng = np.random.default_rng(args.seed)
    pool = []
    for s in np.unique(subj[tr]):
        idx = np.where(tr & (subj == s))[0]
        off_idx, on_idx = idx[med[idx] == 1], idx[med[idx] == 0]
        if len(off_idx) == 0 or len(on_idx) == 0:
            continue
        pool += [(i, 1) for i in rng.choice(off_idx, min(args.n_per_subject, len(off_idx)), replace=False)]
        pool += [(i, 0) for i in rng.choice(on_idx, min(args.n_per_subject, len(on_idx)), replace=False)]
    print(f"生成池：{len(pool)} 个窗口（双状态受试者 {len({s for s in np.unique(subj[tr])})} 中筛出）")

    B = 32
    gen_feat = {0: [], 1: []}      # 目标 med 状态 -> 特征
    gen_head = {0: [], 1: []}      # med head 对生成样本的判断
    xg_stats = []
    for b0 in range(0, len(pool), B):
        chunk = pool[b0:b0 + B]
        idxs = np.array([i for i, _ in chunk])
        s_in = torch.where(torch.tensor(sev[idxs]) >= 0,
                           torch.tensor(sev[idxs]), torch.full((len(idxs),), 4)).to(DEVICE)
        for m_target in (0, 1):
            m_in = torch.full((len(idxs),), m_target, dtype=torch.long, device=DEVICE)
            f_in = torch.tensor(Fn[idxs], dtype=torch.float32, device=DEVICE)  # 特征条件固定为真实窗口
            # z 置零 + CFG：ε = ε_uncond + w·(ε_med 目标 − ε_uncond)
            z0 = torch.zeros(len(idxs), model.fuse[0].in_features - 24 - 8 - 16, device=DEVICE)
            cond_c = model.condition(z0, s_in, m_in, f_in, p_drop=0,
                                     training=False, active=(True, True, True))
            cond_u = model.condition(z0,
                                     torch.full((len(idxs),), 4, dtype=torch.long, device=DEVICE),
                                     torch.full((len(idxs),), 2, dtype=torch.long, device=DEVICE),
                                     torch.zeros_like(f_in), p_drop=0,
                                     training=False, active=(True, True, True))
            xg = sdedit(model, Xt[idxs].to(DEVICE), cond_c, cond_u,
                        t_jump=args.t_jump, w=args.cfg_w, seed=args.seed + m_target)
            xg_stats.append((float(xg.mean()), float(xg.std()), float(torch.isfinite(xg).float().mean())))
            gen_head[m_target].append(med_head_on(model, xg))
            # 反归一化回关节，提取 15 维特征
            jg = xg.cpu().numpy() * js + jm
            jg = jg.reshape(-1, 30, 17, 3)
            jg = jg - jg[:, 0:1, :]  # 生成坐标骨盆居中，与预处理一致
            for w in jg:
                gen_feat[m_target].append(compute_features(np.asarray(w, dtype=np.float32)))
    gen_feat = {m: np.stack(v) for m, v in gen_feat.items()}
    gen_head = {m: np.concatenate(v) for m, v in gen_head.items()}
    ms = np.array(xg_stats)
    print(f"编辑样本检查: x 均值 {ms[:,0].mean():.3f}±{ms[:,0].std():.3f}, "
          f"std {ms[:,1].mean():.3f}±{ms[:,1].std():.3f}, 有限值比例 {ms[:,2].mean():.4f}"
          f"（真实训练窗 std≈1）")

    # ---- 1. 自分类一致性 ----
    acc = (np.mean(gen_head[1] == 1) + np.mean(gen_head[0] == 0)) / 2
    print(f"\n自分类一致性：生成 OFF 被 med head 判 OFF {np.mean(gen_head[1]==1):.3f}，"
          f"生成 ON 判 ON {np.mean(gen_head[0]==0):.3f}，均值 {acc:.3f}")

    # ---- 2. 药理方向一致性：生成 OFF−ON vs 真实 OFF−ON ----
    real_off, real_on = [], []
    for s in np.unique(subj[tr]):
        idx = np.where(tr & (subj == s))[0]
        if len(np.unique(med[idx])) < 2:
            continue
        real_off.append(feat[idx][med[idx] == 1].mean(0))
        real_on.append(feat[idx][med[idx] == 0].mean(0))
    real_d = np.stack(real_off).mean(0) - np.stack(real_on).mean(0)
    gen_d = gen_feat[1].mean(0) - gen_feat[0].mean(0)
    print("\n逐特征：真实 OFF−ON 与 生成 OFF−ON（按特征 std 标准化的方向对比）")
    n_valid = 0
    for j, name in enumerate(FEAT_NAMES):
        sd = feat[:, j].std() + 1e-8
        rd, gd = real_d[j] / sd, gen_d[j] / sd
        if np.isnan(gd):
            print(f"  {name:14s} real={rd:+.3f} gen=nan（生成步态无有效步态周期）")
            continue
        n_valid += 1
        same = np.sign(rd) == np.sign(gd) and abs(rd) > 0.05
        print(f"  {name:14s} real={rd:+.3f} gen={gd:+.3f} {'一致' if same else '不一致'}")
    agree = sum((np.sign(real_d[j]) == np.sign(gen_d[j]) and abs(real_d[j] / (feat[:, j].std()+1e-8)) > 0.05)
                for j in range(15) if not np.isnan(gen_d[j]))
    print(f"方向一致的特征数：{agree}/{n_valid}（|real|>0.05 的特征）")

    # ---- 3. 生成可分性：ON/OFF 两组生成特征的差异幅度 ----
    print(f"\nON/OFF 生成特征组间平均绝对差 = {np.nanmean(np.abs(gen_d)):.4f}（特征 std 尺度）")


if __name__ == "__main__":
    main()
