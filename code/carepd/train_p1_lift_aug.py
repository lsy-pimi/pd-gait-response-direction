# -*- coding: utf-8 -*-
"""把条件生成接回序数头：两阶段增广对照（同 6 折、同 50 轮、同评估）。

阶段 1：折内训练生成器（LiftModel，p_zdrop=0.5，让 denoiser 学会只凭任务码去噪）
阶段 2：按类配额用 50 步 DDIM 生成合成窗，拼进训练集，重训一个全新模型，只在真实测试窗上评估

设计红线：
  - 生成器只用本折训练受试者；采样时 z=0、条件只用训练集的类统计量 → 无测试信息
  - 归一化 jm/js 只取真实训练受试者；合成窗按"反归一化 → 骨盆归零 → 再归一化"回到同一空间
  - 合成窗不参与折划分、不参与归一化、不进测试集
"""
import os
import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import train_p1 as base
from train_p1_lift import LiftModel, coral_loss, make_sampler

DEVICE = base.DEVICE
CLIP = 8.0          # 归一化空间截断，防止个别维度爆炸污染分类器


def ordinal_target_dist(sev_tr, frac):
    """每类需要生成多少；目标 = frac * 最大类训练窗数，只补不足的类。"""
    cnt = np.bincount(sev_tr[sev_tr >= 0], minlength=4)
    tgt = int(frac * cnt.max())
    return cnt, {k: max(0, tgt - int(cnt[k])) for k in range(len(cnt))}


def fit(model, Xt, St, Mt, Ft, idx, args, seed, p_zdrop=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = TensorDataset(Xt[idx], St[idx], Mt[idx], Ft[idx])
    if args.bal:
        dl = DataLoader(ds, batch_size=args.bs, sampler=make_sampler(St[idx].numpy(), args.bal_cap),
                        drop_last=False)
    else:
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=False)
    model.p_uncond = args.p_uncond
    model.p_zdrop = p_zdrop
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    for ep in range(args.epochs):
        for xb, sb, mb, fb in dl:
            xb, sb, mb, fb = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE)
            B = xb.size(0)
            s_in = torch.where(sb >= 0, sb, torch.full_like(sb, 4))
            m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
            f_in = torch.zeros_like(fb)
            valid_f = (fb.abs().sum(-1) > 0)
            f_in[valid_f] = fb[valid_f]
            sl, ml, fl, cond = model(xb, s_in, m_in, f_in, p_drop=args.pdrop,
                                     active=args.active, cond_mode="teacher")
            t = torch.randint(0, 1000, (B,), device=DEVICE)
            noise = torch.randn_like(xb)
            at = alphas[t].view(-1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            eps = model.denoiser(xt, t, cond)
            l_diff = F.mse_loss(eps, noise)
            svalid = sb >= 0
            mvalid = mb >= 0
            if args.ord:
                l_sev = coral_loss(model.last_thr[svalid], sb[svalid]) if svalid.any() else 0.0
            else:
                l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
            l_med = (F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float())
                     if mvalid.any() else 0.0)
            l_feat = F.smooth_l1_loss(fl[valid_f], fb[valid_f]) if valid_f.any() else 0.0
            loss = l_diff + args.w_sev * l_sev + args.w_med * l_med + args.w_feat * l_feat
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep + 1) % 10 == 0:
            print(f"    ep {ep+1}/{args.epochs} loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def ddim_sample(model, x, cond, steps=50, eta=0.0):
    """DDIM(η=0) 确定性采样。

    与 train_p1.qsample 的关键差别：每一步用
        x_{t-1} = sqrt(ab_prev) * x0_pred + sqrt(1-ab_prev) * eps_pred
    而不是把 sqrt(1-ab_prev) 幅度的新噪声直接加到 x0_pred 上。后者等于每步把
    样本重新噪回全幅噪声，轨迹永远不收敛（实测合成窗与最近真实窗距离 306，
    而真实窗间距只有 6.5）。
    """
    device = x.device
    betas = torch.linspace(1e-4, 0.02, 1000, device=device)
    ab = torch.cumprod(1 - betas, 0)
    idx = torch.linspace(0, 999, steps).long()
    x_t = x.clone()
    for i in range(steps - 1, -1, -1):
        a_t = ab[idx[i]]
        a_p = ab[idx[i - 1]] if i > 0 else torch.tensor(1.0, device=device)
        eps = model.denoiser(x_t, torch.full((x.size(0),), float(idx[i]), device=device), cond)
        x0 = ((x_t - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-4, 4)
        x_t = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
        if eta > 0 and i > 0:
            sig = eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
            x_t = x_t + sig * torch.randn_like(x_t)
    return x_t


@torch.no_grad()
def gen_synth(gen, n, sev_code, med_code, fmean, jm, js, steps=50, bs=256, jitter=0.05,
              seed=0, zsrc="zero", zpool=None):
    """按类统计量生成 n 个合成窗，返回归一化空间的张量（与真实 X 同一口径）。

    zsrc="zero"  ：z=0，只凭任务码（与训练时 p_zdrop 一致才在分布内）
    zsrc="train" ：z 取该类真实训练窗的编码，条件仍用类统计量
    zsrc="window"：z 与条件都取某个真实训练窗自己的（用于自检：应近似重建）
    """
    gen.eval()
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n, bs):
        nb = min(bs, n - start)
        s = torch.full((nb,), sev_code, dtype=torch.long, device=DEVICE)
        m = torch.full((nb,), med_code, dtype=torch.long, device=DEVICE)
        fc = torch.tensor(fmean, dtype=torch.float32, device=DEVICE).repeat(nb, 1)
        fc = fc + torch.tensor(rng.normal(0, jitter, (nb, fmean.shape[0])).astype(np.float32),
                               device=DEVICE)
        if zsrc in ("train", "window") and zpool is not None:
            xp, sp, mp, fp = zpool
            idx = torch.randint(0, len(xp), (nb,))
            with torch.no_grad():
                z = gen.encoder(xp[idx].to(DEVICE).reshape(len(idx), 30, 17, 3))
            if zsrc == "window":      # 连条件也用该窗自己的标签/特征 → 检验能否重建（采样器自检）
                s = sp[idx].to(DEVICE)
                m = torch.where(mp[idx].to(DEVICE) >= 0, mp[idx].to(DEVICE),
                                torch.full_like(mp[idx].to(DEVICE), 2))
                fc = fp[idx].to(DEVICE)
        else:
            z = torch.zeros(nb, 64, device=DEVICE)          # 只凭任务码，不用身份
        cond = gen.condition(z, s, m, fc, p_drop=0.0, training=False, active=(True, True, True))
        xg = ddim_sample(gen, torch.randn(nb, int(np.prod(jm.shape)), device=DEVICE), cond, steps=steps)
        # 反归一化 → 骨盆归零 → 再归一化，保证与真实窗同一物理口径
        j = xg.cpu().numpy().reshape(-1, 30, 17, 3) * js.reshape(1, 30, 17, 3) + jm.reshape(1, 30, 17, 3)
        j = j - j[:, 0:1]
        xr = ((j - jm.reshape(1, 30, 17, 3)) / js.reshape(1, 30, 17, 3)).reshape(nb, -1)
        # 采样可能产生 inf/nan（尤其实训轮数少时）：剔除坏样本，越界值截断
        bad = ~np.isfinite(xr).all(1)
        if bad.any():
            print(f"      [warn] class{sev_code} 丢弃 {int(bad.sum())}/{nb} 个非有限样本", flush=True)
            xr = xr[~bad]
            if len(xr) == 0:
                continue
        xr = np.clip(xr, -CLIP, CLIP)
        out.append(torch.tensor(xr, dtype=torch.float32))
    if not out:
        return torch.zeros((0, int(np.prod(jm.shape))), dtype=torch.float32)
    return torch.cat(out, 0)


@torch.no_grad()
def evaluate(model, Xt, te, sev, med, feat, Fn, subj, walks_all, args):
    model.eval()
    sev_prob, med_prob, feat_pred, walks = [], [], [], []
    pred_sev = []
    for i in np.where(te)[0]:
        xb = Xt[i:i + 1].to(DEVICE)
        dummy_s = torch.tensor([4], device=DEVICE)
        dummy_m = torch.tensor([2], device=DEVICE)
        dummy_f = torch.zeros((1, Fn.shape[1]), device=DEVICE)
        sl, ml, fl, _ = model(xb, dummy_s, dummy_m, dummy_f, p_drop=0,
                              active=args.active, cond_mode="uncond")
        pred_sev.append(sl.argmax(-1).item())
        med_prob.append(float(torch.sigmoid(ml).item()))
        sev_prob.append(torch.softmax(sl, -1).cpu().numpy()[0])
        feat_pred.append(fl.cpu().numpy()[0])
        walks.append(str(walks_all[i]))
    return dict(subject=subj[te], walk=np.array(walks),
                med_prob=np.array(med_prob), sev_prob=np.stack(sev_prob),
                feat_raw=feat[te], med_true=med[te], sev_true=sev[te],
                sev=np.array(pred_sev), feat_pred=np.stack(feat_pred), feat_true=Fn[te])


def run_fold(cohort, fold, args, d, folds):
    joints, sev, med, feat, subj, walks_all = d
    split = folds[fold]
    tr = np.isin(subj, np.array(split["train"], dtype=str))
    te = np.isin(subj, np.array(split["eval"], dtype=str))
    flat = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat).mean(0)
    js = joints[tr].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr].mean(0)
    fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs
    Xt = torch.tensor(X, dtype=torch.float32)
    St = torch.tensor(sev, dtype=torch.long)
    Mt = torch.tensor(med, dtype=torch.long)
    Ft = torch.tensor(Fn, dtype=torch.float32)
    tr_idx = np.where(tr)[0]

    # ---------- 阶段 1：折内生成器 ----------
    gen = LiftModel(xdim=X.shape[1], ord_head=args.ord, enc=args.enc).to(DEVICE)
    fit(gen, Xt, St, Mt, Ft, tr_idx, args, args.seed, p_zdrop=args.pzdrop)

    # ---------- 阶段 2：按配额生成，拼进训练集 ----------
    cnt, need = ordinal_target_dist(sev[tr_idx], args.aug_frac)
    jmr = jm.reshape(30, 17, 3)
    jsr = js.reshape(30, 17, 3)
    synth_x, synth_s, synth_m, synth_f = [], [], [], []
    for k, n in need.items():
        if n <= 0:
            continue
        mask = tr & (sev == k)
        fmean = Fn[mask].mean(0)
        zpool = (Xt[mask], St[mask], Mt[mask], Ft[mask]) if args.zsrc != "zero" else None
        n_gen = int(np.ceil(n / args.reject)) if args.reject < 1.0 else n
        xs = gen_synth(gen, n_gen, k, 2, fmean, jmr, jsr, steps=args.ddim, seed=args.seed * 100 + k,
                       zsrc=args.zsrc, zpool=zpool)
        if len(xs) == 0:
            print(f"    fold {fold}: class{k} 生成全部失败，跳过", flush=True)
            continue
        n_ok = int(len(xs))
        # 拒绝采样：按到该类真实窗中心的距离排序，保留最近的一部分，压掉过度离散的样本
        if args.reject < 1.0 and n_ok > n:
            center = Xt[mask].mean(0)
            dist = ((xs - center) ** 2).sum(1)
            keep = torch.argsort(dist)[:n]
            xs = xs[keep]
            n_ok = int(len(xs))
        synth_x.append(xs)
        synth_s.append(torch.full((n_ok,), k, dtype=torch.long))
        synth_m.append(torch.full((n_ok,), -1, dtype=torch.long))
        synth_f.append(torch.tensor(np.tile(fmean, (n_ok, 1)), dtype=torch.float32))
        print(f"    fold {fold}: 生成 class{k} {n_ok} 窗（候选 {n_gen}，真实 {int(cnt[k])}，目标 {int(cnt[k]) + n}）", flush=True)
        real = Xt[mask]
        print(f"    fold {fold}: class{k} 均值偏差 |Δ|={float((real.mean(0) - xs.mean(0)).abs().mean()):.3f}，"
              f"真实窗标准差 {float(real.std(0).mean()):.3f}，合成 {float(xs.std(0).mean()):.3f}", flush=True)
        g = torch.Generator().manual_seed(0)
        xs_s = xs[torch.randperm(n_ok, generator=g)[:200]]
        xs_r = real[torch.randperm(len(real), generator=g)[:200]]
        d_syn = torch.cdist(xs_s, real).min(1).values.mean()
        d_real = torch.cdist(xs_r, xs_r).fill_diagonal_(float("inf")).min(1).values.mean()
        print(f"    fold {fold}: class{k} 典型性 合成→真实 {float(d_syn):.2f} / "
              f"真实→真实 {float(d_real):.2f}（比值 {float(d_syn / d_real):.2f}）", flush=True)

    if args.probe_only:
        return dict(probe=True, synth_counts=need, n_real=int(len(tr_idx)),
                    n_synth=int(sum(len(s) for s in synth_x)))

    if synth_x:
        Xa = torch.cat([Xt[tr_idx]] + synth_x, 0)
        Sa = torch.cat([St[tr_idx]] + synth_s, 0)
        Ma = torch.cat([Mt[tr_idx]] + synth_m, 0)
        Fa = torch.cat([Ft[tr_idx]] + synth_f, 0)
        assert torch.isfinite(Xa).all(), "训练集含非有限值，停"
    else:
        Xa, Sa, Ma, Fa = Xt[tr_idx], St[tr_idx], Mt[tr_idx], Ft[tr_idx]

    # 合成窗与真实窗一起参与训练；顺序打乱由 DataLoader 负责
    clf = LiftModel(xdim=X.shape[1], ord_head=args.ord, enc=args.enc).to(DEVICE)
    fit(clf, Xa, Sa, Ma, Fa, torch.arange(len(Xa)), args, args.seed, p_zdrop=0.0)
    r = evaluate(clf, Xt, te, sev, med, feat, Fn, subj, walks_all, args)
    r["synth_counts"] = need
    r["n_real"] = int(len(tr_idx))
    r["n_synth"] = int(sum(len(s) for s in synth_x))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["PD-GaM"])
    ap.add_argument("--folds", default="6fold")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--w-sev", type=float, default=1.0)
    ap.add_argument("--w-med", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=0.5)
    ap.add_argument("--p-uncond", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bal", action="store_true")
    ap.add_argument("--bal-cap", type=float, default=8.0)
    ap.add_argument("--ord", action="store_true")
    ap.add_argument("--enc", choices=["base", "deep"], default="base")
    ap.add_argument("--aug-frac", type=float, default=0.5, help="目标 = frac*最大类训练窗数，只补不足的类")
    ap.add_argument("--ddim", type=int, default=50)
    ap.add_argument("--reject", type=float, default=0.7,
                    help="拒绝采样保留比例（先生成 1/reject 倍候选，再按到类中心距离取最近部分）")
    ap.add_argument("--pzdrop", type=float, default=0.5,
                    help="阶段 1 训练时把 z 置零的概率；要让 z=0 采样在分布内就设 1.0")
    ap.add_argument("--zsrc", choices=["zero", "train", "window"], default="zero",
                    help="采样时的 z 来源：zero=只凭任务码；train=该类真实训练窗编码；window=自检重建")
    ap.add_argument("--probe-only", action="store_true", help="只做生成与质量诊断，不训练分类器")
    ap.add_argument("--tag", default="aug")
    ap.add_argument("--max-folds", type=int, default=0)
    args = ap.parse_args()
    args.active = (args.w_sev > 0, args.w_med > 0, args.w_feat > 0)

    for cohort in args.cohorts:
        z = np.load(os.path.join(base.PROC, f"{cohort}.npz"))
        d = (z["joints"], z["severity"], z["medication"], z["feat"], z["subject"], z["walk"])
        folds = pickle.load(open(base.fold_file(cohort, args.folds), "rb"))
        res = []
        for fold in range(1, len(folds) + 1):
            if args.max_folds and fold > args.max_folds:
                break
            print(f"  --- fold {fold} ---", flush=True)
            res.append(run_fold(cohort, fold, args, d, folds))

        if args.probe_only:
            print(f"=== probe | aug_frac={args.aug_frac} pzdrop={args.pzdrop} zsrc={args.zsrc} ===")
            for i, r in enumerate(res):
                print(f"  fold{i+1}: need={r['synth_counts']} n_real={r['n_real']} n_synth={r['n_synth']}")
            continue

        wy = np.concatenate([r["sev_true"] for r in res])
        wp = np.concatenate([r["sev"] for r in res])
        print(f"=== {cohort} {args.folds} | aug_frac={args.aug_frac} ord={args.ord} ===")
        print("severity_window", base.metrics_sev(wy, wp))
        ys = np.concatenate([base.subject_vote(r["sev_true"], r["sev"], r["subject"])[0] for r in res])
        ps = np.concatenate([base.subject_vote(r["sev_true"], r["sev"], r["subject"])[1] for r in res])
        print("severity", base.metrics_sev(ys, ps))
        print("features_window", base.metrics_feat(np.concatenate([r["feat_true"] for r in res]),
                                                   np.concatenate([r["feat_pred"] for r in res])))

        op = os.path.join(base.RES_DIR, f"preds_{cohort}_{args.folds}_seed{args.seed}_{args.tag}.npz")
        np.savez_compressed(
            op, subject=np.concatenate([r["subject"] for r in res]),
            walk=np.concatenate([r["walk"] for r in res]),
            med_prob=np.concatenate([r["med_prob"] for r in res]),
            med_true=np.concatenate([r["med_true"] for r in res]),
            sev_true=wy, sev_prob=np.concatenate([r["sev_prob"] for r in res]),
            feat_raw=np.concatenate([r["feat_raw"] for r in res]),
            feat_pred=np.concatenate([r["feat_pred"] for r in res]),
            feat_true=np.concatenate([r["feat_true"] for r in res]))
        info = os.path.join(base.RES_DIR, f"aug_counts_{args.tag}_seed{args.seed}.json")
        with open(info, "w", encoding="utf-8") as f:
            json.dump({f"fold{i+1}": dict(need=r["synth_counts"], n_real=r["n_real"],
                                          n_synth=r["n_synth"]) for i, r in enumerate(res)},
                      f, ensure_ascii=False, indent=2)
        print("saved", op, flush=True)


if __name__ == "__main__":
    main()
