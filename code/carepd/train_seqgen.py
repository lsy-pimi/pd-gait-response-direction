# -*- coding: utf-8 -*-
"""v2（序列 z）训练与生成质量门控。

三种模式：
  --mode cls   只当分类器训（p_zdrop=0），用于验证"换成序列 z 后分类口径不变"
  --mode gen   只训生成（p_zdrop=1.0），并定期报告重建距离 —— 这是增广的准入条件
  --mode both  联合训练

监控指标（每 --probe-every 轮）：
  recon  = 给模型它自己那扇窗的序列编码 + 自己的标签，DDIM 采样后与原窗的欧氏距离
  typical= 只凭类码生成（h=0），合成窗到最近真实同类窗的距离
  参照 NN  = 真实窗到最近真实窗的距离（同类，留一）
  准入门槛：recon / NN <= --gate（默认 1.5）
"""
import os
import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import train_p1 as base
from model_seqgen import SeqGenModel, coral_loss

DEVICE = base.DEVICE


@torch.no_grad()
def ddim_sample(model, x, cond, steps=50, eta=0.0, cond_null=None, w=1.0):
    device = x.device
    betas = torch.linspace(1e-4, 0.02, 1000, device=device)
    ab = torch.cumprod(1 - betas, 0)
    idx = torch.linspace(0, 999, steps).long()
    x_t = x.clone()
    for i in range(steps - 1, -1, -1):
        a_t = ab[idx[i]]
        a_p = ab[idx[i - 1]] if i > 0 else torch.tensor(1.0, device=device)
        tt = torch.full((x.size(0),), float(idx[i]), device=device)
        x0, eps = model.predict(x_t, tt, cond)
        if cond_null is not None and w > 1.0:                 # CFG：沿 "有/无类码" 方向放大
            x0n, epsn = model.predict(x_t, tt, cond_null)
            x0 = x0n + w * (x0 - x0n)
            eps = epsn + w * (eps - epsn)
        x0 = x0.clamp(-4, 4)
        x_t = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
        if eta > 0 and i > 0:
            sig = eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
            x_t = x_t + sig * torch.randn_like(x_t)
    return x_t


@torch.no_grad()
def null_cond(model, B, fd):
    return model.condition(torch.zeros(B, model.T, 64, device=DEVICE),
                           torch.full((B,), 4, dtype=torch.long, device=DEVICE),
                           torch.full((B,), 2, dtype=torch.long, device=DEVICE),
                           torch.zeros(B, fd, device=DEVICE), p_drop=0.0, training=False)


def probe(model, Xt, St, Mt, Ft, idx_real, k_class, steps, jm, js, w=1.0):
    """返回 recon 距离、typical 距离、以及真实窗 NN 参照。"""
    model.eval()
    fd = Ft.shape[1]
    xr = Xt[idx_real].to(DEVICE)
    sr, mr, fr = St[idx_real].to(DEVICE), Mt[idx_real].to(DEVICE), Ft[idx_real].to(DEVICE)
    m_clip = torch.where(mr >= 0, mr, torch.full_like(mr, 2))
    # (a) 自重建：z 与条件都用这扇窗自己的
    h, _ = model.encode(xr)
    cond = model.condition(h, sr, m_clip, fr, p_drop=0.0, training=False)
    xg = ddim_sample(model, torch.randn_like(xr), cond, steps=steps,
                     cond_null=null_cond(model, xr.size(0), fd), w=w)
    recon = float((xg - xr).norm(dim=1).mean())
    # (b) 只凭类码：h 置零，条件用该类训练均值特征
    n = min(200, len(idx_real))
    fmean = Ft[idx_real[:n]].mean(0, keepdim=True).to(DEVICE).repeat(n, 1)
    cond0 = model.condition(torch.zeros(n, model.T, 64, device=DEVICE),
                            torch.full((n,), k_class, dtype=torch.long, device=DEVICE),
                            torch.full((n,), 2, dtype=torch.long, device=DEVICE),
                            fmean, p_drop=0.0, training=False)
    xg0 = ddim_sample(model, torch.randn(n, xr.size(1), device=DEVICE), cond0, steps=steps,
                      cond_null=null_cond(model, n, fd), w=w)
    real_c = Xt[(St == k_class)][:200].cpu()
    dd = torch.cdist(xg0.cpu(), real_c).min(1).values
    nn = torch.cdist(real_c, real_c).fill_diagonal_(float("inf")).min(1).values
    # 类均值姿势作为"退化生成器"下界
    mu = real_c.mean(0, keepdim=True)
    dmu = torch.cdist(mu, real_c)[0]
    recon_med = float((xg - xr).norm(dim=1).median())
    model.train()
    return (float(recon), float(dd.mean()), float(nn.mean()),
            float(dd.median()), float(nn.median()), float(dmu.mean()), recon_med)


@torch.no_grad()
def diag(model, Xt, St, Ft, idx, jm, js):
    """分辨"模型不会去噪"还是"采样路径错"：单步 x0 还原 vs 不同起点的 DDIM 重建。"""
    model.eval()
    x0 = Xt[idx].to(DEVICE)
    B = x0.size(0)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    ab = torch.cumprod(1 - betas, 0)
    s_vec = torch.full((B,), 3, dtype=torch.long, device=DEVICE)
    m_vec = torch.full((B,), 2, dtype=torch.long, device=DEVICE)
    fmean = Ft[idx].mean(0, keepdim=True).to(DEVICE).repeat(B, 1)
    h, _ = model.encode(x0)
    cond = model.condition(h, St[idx].to(DEVICE), m_vec, fmean, p_drop=0.0, training=False)
    print("    [diag] 单步 x0 还原（给定真实 z+类码）", flush=True)
    for t in (50, 200, 400, 600, 800, 950):
        a = ab[t]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * torch.randn_like(x0)
        x0h = model.predict(xt, torch.full((B,), float(t), device=DEVICE), cond)[0].clamp(-4, 4)
        print(f"      t={t:4d}  ||x0h-x0||={float((x0h-x0).norm(dim=1).mean()):7.2f}"
              f"  rms(x0h)={float(x0h.pow(2).mean().sqrt()):5.2f}"
              f"  rms(x0)={float(x0.pow(2).mean().sqrt()):5.2f}", flush=True)
    aT = ab[950]
    xt_T = aT.sqrt() * x0 + (1 - aT).sqrt() * torch.randn_like(x0)
    xg = ddim_sample(model, xt_T, cond, steps=50)
    print(f"    [diag] 从加噪起点(x_T←真实窗)50 步 DDIM: {float((xg-x0).norm(dim=1).mean()):.2f}", flush=True)
    model.train()


def build(cohort, folds_name, args):
    z = np.load(os.path.join(base.PROC, f"{cohort}.npz"))
    joints, sev, med, feat, subj, walk = (z["joints"], z["severity"], z["medication"],
                                          z["feat"], z["subject"], z["walk"])
    folds = pickle.load(open(base.fold_file(cohort, folds_name), "rb"))
    return dict(joints=joints, sev=sev, med=med, feat=feat, subj=subj, walk=walk, folds=folds)


def run_fold(cohort, fold, args, d):
    joints, sev, med, feat, subj, folds = d["joints"], d["sev"], d["med"], d["feat"], d["subj"], d["folds"]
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
    tr_idx, te_idx = np.where(tr)[0], np.where(te)[0]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = SeqGenModel(xdim=X.shape[1]).to(DEVICE)
    model.p_zdrop = args.pzdrop
    model.pred = args.pred
    model.den_kind = args.den
    model.p_uncond = args.p_uncond
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    dl = DataLoader(TensorDataset(Xt[tr_idx], St[tr_idx], Mt[tr_idx], Ft[tr_idx]),
                    batch_size=args.bs, shuffle=True, drop_last=False)

    probe_idx = tr_idx[(sev[tr_idx] == args.probe_class)][: args.probe_n]
    if len(probe_idx) < 20:                       # 该折 3 级太少时退回全类
        probe_idx = tr_idx[: args.probe_n]
    jmr, jsr = jm.reshape(30, 17, 3), js.reshape(30, 17, 3)

    for ep in range(args.epochs):
        model.train()
        run_diff, nb = 0.0, 0
        for xb, sb, mb, fb in dl:
            xb, sb, mb, fb = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE)
            B = xb.size(0)
            s_in = torch.where(sb >= 0, sb, torch.full_like(sb, 4))
            m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
            valid_f = (fb.abs().sum(-1) > 0)
            f_in = torch.zeros_like(fb)
            f_in[valid_f] = fb[valid_f]
            sl, ml, fl, cond = model(xb, s_in, m_in, f_in, p_drop=args.pdrop,
                                     active=args.active, cond_mode="teacher", ord_head=args.ord)
            t = torch.randint(0, 1000, (B,), device=DEVICE)
            noise = torch.randn_like(xb)
            at = alphas[t].view(-1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            eps = model.denoise(xt, t, cond)
            l_diff = F.mse_loss(eps, model.target(xb, t, noise))
            l_sev = l_med = l_feat = 0.0
            if args.mode in ("cls", "both"):
                svalid, mvalid = sb >= 0, mb >= 0
                if args.ord:
                    l_sev = coral_loss(model.last_thr[svalid], sb[svalid]) if svalid.any() else 0.0
                else:
                    l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
                l_med = (F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float())
                         if mvalid.any() else 0.0)
                l_feat = F.smooth_l1_loss(fl[valid_f], fb[valid_f]) if valid_f.any() else 0.0
            wd = args.w_diff if args.mode != "cls" else 1.0
            loss = wd * l_diff + args.w_sev * l_sev + args.w_med * l_med + args.w_feat * l_feat
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_diff += float(l_diff)
            nb += 1

        if args.mode != "cls":
            print(f"    ep{ep+1:3d} l_diff={run_diff/max(nb,1):.4f}", flush=True)
        if args.mode != "cls" and ((ep + 1) % args.probe_every == 0 or ep == args.epochs - 1):
            rec, typ, nn_ref, typ_med, nn_med, dmu, rec_med = probe(
                model, Xt, St, Mt, Ft, probe_idx, args.probe_class,
                args.ddim, jmr, jsr, w=args.w_cfg)
            ok = "PASS" if rec / max(nn_ref, 1e-6) <= args.gate else "fail"
            print(f"    ep{ep+1:3d} recon={rec:7.2f} typical={typ:7.2f} NN={nn_ref:5.2f} "
                  f"recon/NN={rec/nn_ref:6.2f} [{ok}] | 中位 recon={rec_med:6.2f} typ={typ_med:6.2f}"
                  f" NN={nn_med:5.2f} | 类均={dmu:7.2f}", flush=True)
        elif args.mode == "cls" and (ep + 1) % 10 == 0:
            print(f"    ep{ep+1}/{args.epochs} loss {loss.item():.4f}", flush=True)

    if args.diag:
        diag(model, Xt, St, Ft, probe_idx, jmr, jsr)


    if args.save_ckpt:
        os.makedirs(args.save_ckpt, exist_ok=True)
        cp = os.path.join(args.save_ckpt, f"{cohort}_{args.folds}_fold{fold}_{args.tag}.pt")
        torch.save({"sd": model.state_dict(), "jm": jm, "js": js, "fm": fm, "fs": fs}, cp)

    if args.mode in ("gen",):
        return None

    model.eval()
    sev_prob, med_prob, fp, walks, pred = [], [], [], [], []
    with torch.no_grad():
        for i in te_idx:
            xb = Xt[i:i + 1].to(DEVICE)
            sl, ml, fl, _ = model(xb, torch.tensor([4], device=DEVICE),
                                  torch.tensor([2], device=DEVICE),
                                  torch.zeros((1, Fn.shape[1]), device=DEVICE),
                                  p_drop=0, active=args.active, cond_mode="uncond",
                                  ord_head=args.ord)
            pred.append(int(sl.argmax(-1)))
            med_prob.append(float(torch.sigmoid(ml)))
            sev_prob.append(torch.softmax(sl, -1).cpu().numpy()[0])
            fp.append(fl.cpu().numpy()[0])
            walks.append(str(d["walk"][i]))
    return dict(subject=subj[te], walk=np.array(walks), med_prob=np.array(med_prob),
                med_true=med[te], sev_true=sev[te], sev=np.array(pred),
                sev_prob=np.stack(sev_prob), feat_pred=np.stack(fp), feat_true=Fn[te],
                feat_raw=feat[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="PD-GaM")
    ap.add_argument("--folds", default="6fold")
    ap.add_argument("--mode", choices=["cls", "gen", "both"], default="cls")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--p-uncond", type=float, default=0.0)
    ap.add_argument("--w-diff", type=float, default=1.0)
    ap.add_argument("--w-sev", type=float, default=1.0)
    ap.add_argument("--w-med", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=0.5)
    ap.add_argument("--ord", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-class", type=int, default=3)
    ap.add_argument("--probe-n", type=int, default=200)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--ddim", type=int, default=50)
    ap.add_argument("--w-cfg", type=float, default=1.0, help="采样期 CFG 强度，>1 需 --p-uncond>0")
    ap.add_argument("--gate", type=float, default=1.5)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--pred", choices=["eps", "v", "x0"], default="eps")
    ap.add_argument("--den", choices=["mlp", "conv"], default="mlp")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--tag", default="seqgen")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--pzdrop", type=float, default=-1.0,
                    help="训练时把序列 z 置零的概率；默认 cls=0，gen/both=0.2")
    args = ap.parse_args()
    if args.pzdrop < 0:
        args.pzdrop = 0.0 if args.mode == "cls" else 0.2
    args.active = (args.w_sev > 0, args.w_med > 0, args.w_feat > 0) if args.mode != "gen" else \
                  (True, True, True)

    d = build(args.cohort, args.folds, args)
    res = []
    for fold in range(1, len(d["folds"]) + 1):
        if args.max_folds and fold > args.max_folds:
            break
        print(f"  --- fold {fold} ({args.mode}) ---", flush=True)
        r = run_fold(args.cohort, fold, args, d)
        if r is not None:
            res.append(r)

    if args.mode == "gen" or not res:
        print("gen-only 模式：只产出 checkpoint 与质量日志，不评估分类")
        return
    wy = np.concatenate([r["sev_true"] for r in res])
    wp = np.concatenate([r["sev"] for r in res])
    print(f"=== {args.cohort} {args.folds} | mode={args.mode} ord={args.ord} ===")
    print("severity_window", base.metrics_sev(wy, wp))
    ys = np.concatenate([base.subject_vote(r["sev_true"], r["sev"], r["subject"])[0] for r in res])
    ps = np.concatenate([base.subject_vote(r["sev_true"], r["sev"], r["subject"])[1] for r in res])
    print("severity", base.metrics_sev(ys, ps))
    op = os.path.join(base.RES_DIR, f"preds_{args.cohort}_{args.folds}_seed{args.seed}_{args.tag}.npz")
    np.savez_compressed(op, subject=np.concatenate([r["subject"] for r in res]),
                        walk=np.concatenate([r["walk"] for r in res]),
                        med_prob=np.concatenate([r["med_prob"] for r in res]),
                        med_true=np.concatenate([r["med_true"] for r in res]),
                        sev_true=wy, sev_prob=np.concatenate([r["sev_prob"] for r in res]),
                        feat_raw=np.concatenate([r["feat_raw"] for r in res]),
                        feat_pred=np.concatenate([r["feat_pred"] for r in res]),
                        feat_true=np.concatenate([r["feat_true"] for r in res]))
    print("saved", op, flush=True)


if __name__ == "__main__":
    main()
