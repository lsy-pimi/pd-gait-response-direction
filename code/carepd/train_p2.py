"""P2: 跨队列联合训练——标签不共享（BMCLab 有服药/严重度，PD-GaM/3DGait/T-SDU-PD 只有严重度）。

协议：四队列 fixed 官方划分，训练集 = 各队列 train 并集，测试集 = 各队列 eval 并集；
受试者加 cohort 前缀保证隔离。损失对缺失标签自动跳过（架构的 [MISSING] token 处理）。
评估：池化指标 + 按队列分解，回答「共享编码器能否从不相交的标签源学到各任务」。
"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import (MultiTaskDiffusion, pcgrad_step, metrics_sev, metrics_med,
                      metrics_feat, PROC, RES_DIR, DEVICE, FOLD_DIR)

COHORTS = ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD"]
FIXED = {"BMCLab": "BMCLab_fixed.pkl", "PD-GaM": "PD-GaM_authors_fixed.pkl",
         "3DGait": "3DGait_fixed.pkl", "T-SDU-PD": "T-SDU-PD_PD_fixed.pkl"}


def load_pool():
    js, sv, md, ft, sj, ch = [], [], [], [], [], []
    for c in COHORTS:
        d = np.load(os.path.join(PROC, f"{c}.npz"))
        n = len(d["joints"])
        js.append(d["joints"]); sv.append(d["severity"]); md.append(d["medication"])
        ft.append(d["feat"]); ch.append(np.full(n, c))
        sj.append(np.array([f"{c}:{s}" for s in d["subject"]]))
    return (np.concatenate(js), np.concatenate(sv), np.concatenate(md),
            np.concatenate(ft), np.concatenate(sj), np.concatenate(ch))


def fixed_split():
    tr_sub, te_sub = [], []
    for c in COHORTS:
        v = pickle.load(open(os.path.join(FOLD_DIR, FIXED[c]), "rb"))[1]
        tr_sub += [f"{c}:{s}" for s in v["train"]]
        te_sub += [f"{c}:{s}" for s in v["eval"]]
    return set(tr_sub), set(te_sub)


def run_eval(model, Xt, St, Mt, Ft, te_idx):
    model.eval()
    preds = {k: [] for k in ("sev", "med", "feat")}
    with torch.no_grad():
        for i in te_idx:
            xb = Xt[i:i + 1].to(DEVICE)
            d_s = torch.tensor([4], device=DEVICE)
            d_m = torch.tensor([2], device=DEVICE)
            d_f = torch.zeros((1, Ft.shape[1]), device=DEVICE)
            sl, ml, fl, _ = model(xb, d_s, d_m, d_f, p_drop=0,
                                  active=(True, True, True), cond_mode="uncond")
            preds["sev"].append(sl.argmax(-1).item())
            preds["med"].append(float(torch.sigmoid(ml).item()) > 0.5)
            preds["feat"].append(fl.cpu().numpy()[0])
    y_sev = np.array([St[i] for i in te_idx])
    y_med = np.array([Mt[i] for i in te_idx])
    y_feat = np.stack([Ft[i] for i in te_idx])
    p_sev = np.array(preds["sev"])
    p_med = np.array(preds["med"])
    p_feat = np.stack(preds["feat"])
    return dict(sev=(y_sev, p_sev), med=(y_med, p_med), feat=(y_feat, p_feat))


def med_metrics_valid(y, p):
    """服药指标只在有标签（y>=0）的子集上计算；无标签返回 None。"""
    y, p = np.asarray(y), np.asarray(p)
    m = y >= 0
    if m.sum() == 0 or len(np.unique(y[m])) < 2:
        return None
    return metrics_med(y[m], p[m].astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-epochs", default="30,40,50")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    eval_at = set(int(x) for x in args.eval_epochs.split(",") if x.strip())

    joints, sev, med, feat, subj, coh = load_pool()
    tr_sub, te_sub = fixed_split()
    tr = np.isin(subj, np.array(sorted(tr_sub)))
    te = np.isin(subj, np.array(sorted(te_sub)))
    print(f"pool: train {tr.sum()} win / test {te.sum()} win "
          f"({len(tr_sub)} vs {len(te_sub)} subjects)")

    flat = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat).mean(0)
    js = joints[tr].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs
    Xt = torch.tensor(X, dtype=torch.float32)
    St = torch.tensor(sev, dtype=torch.long)
    Mt = torch.tensor(med, dtype=torch.long)
    Ft = torch.tensor(Fn, dtype=torch.float32)
    dl = DataLoader(TensorDataset(Xt[tr], St[tr], Mt[tr], Ft[tr]),
                    batch_size=args.bs, shuffle=True)

    model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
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
            # 关键：损失只对有标签的样本计算；-1 目标进入 CE/BCE 会污染梯度（P2 首跑失败的根因）
            svalid = sb >= 0
            mvalid = mb >= 0
            l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
            l_med = (F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float())
                     if mvalid.any() else 0.0)
            l_feat = F.smooth_l1_loss(fl[vf], fb[vf]) if vf.any() else 0.0
            opt.zero_grad()
            (l_diff + l_sev + l_med + l_feat).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep + 1) in eval_at:
            r = run_eval(model, Xt, St, Mt, Ft, list(np.where(te)[0]))
            ms = metrics_sev(*r["sev"])
            mm = med_metrics_valid(*r["med"])
            mf = metrics_feat(*r["feat"])
            med_part = f"medF1={mm['f1']:.4f} medKappa={mm['kappa']:.4f} " if mm else "medF1=n/a medKappa=n/a "
            print(f"CURVE ep={ep+1} sevF1={ms['f1']:.4f} sevKappa={ms['kappa']:.4f} "
                  f"{med_part}"
                  f"featMAE={mf['mae']:.4f} featRHO={mf['rho']:.4f}", flush=True)

    r = run_eval(model, Xt, St, Mt, Ft, list(np.where(te)[0]))
    te_subj, te_coh = subj[te], coh[te]
    print("\n=== P2 pooled (fixed split, 50ep) ===")
    print("severity_window", metrics_sev(*r["sev"]))
    mm = med_metrics_valid(*r["med"])
    print("medication_window", mm if mm else "n/a（池化测试集中无服药标签）")
    print("features_window", metrics_feat(*r["feat"]))
    print("\n=== 按队列分解 ===")
    for c in COHORTS:
        idx = te_coh == c
        if len(np.unique(r["sev"][0][idx])) > 1:
            print(f"  {c:10s} severity_window {metrics_sev(r['sev'][0][idx], r['sev'][1][idx])}")
        msub = med_metrics_valid(r["med"][0][idx], r["med"][1][idx])
        if msub:
            print(f"  {c:10s} medication_window {msub}")
        print(f"  {c:10s} features_window  {metrics_feat(r['feat'][0][idx], r['feat'][1][idx])}")

    torch.save(model.state_dict(), os.path.join(RES_DIR, "p2_pool_model.pt"))
    print("saved model p2_pool_model.pt")


if __name__ == "__main__":
    main()
