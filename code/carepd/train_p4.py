"""P4: 跨站点域适应——LODO（留一阵列/队列out）协议。

针对 P2 的发现：朴素池化训练在跨队列时严重退化（严重度 F1 0.39 vs 单队列 0.96）。
方法对比（在留出队列上评估）：
  base        朴素池化（同 P2）
  dann        + 梯度反转域对抗（encoder z 域不变）
两者都默认使用「按队列各自统计量归一化」（消除输入层的量纲差异，只用无标签信息）。

协议：留出 cohort 全部不参与训练（受试者隔离天然成立）；训练域 = 其余三队列全部受试者。
评估：留出队列上严重度 / 特征窗级指标。
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import MultiTaskDiffusion, metrics_sev, metrics_feat, PROC, RES_DIR, DEVICE

COHORTS = ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD"]


class RevGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = float(lamb)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lamb * g, None


class DomainHead(nn.Module):
    def __init__(self, d, n_dom):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_dom))

    def forward(self, z, lamb):
        return self.net(RevGrad.apply(z, lamb))


def load_data():
    data = {}
    for c in COHORTS:
        d = np.load(os.path.join(PROC, f"{c}.npz"))
        data[c] = dict(joints=d["joints"], sev=d["severity"], med=d["medication"],
                       feat=d["feat"], subj=d["subject"])
    return data


def eval_windows(model, Xt, St, Ft, idx):
    model.eval()
    ps, pf = [], []
    with torch.no_grad():
        for i in idx:
            d_s = torch.tensor([4], device=DEVICE)
            d_m = torch.tensor([2], device=DEVICE)
            d_f = torch.zeros((1, Ft.shape[1]), device=DEVICE)
            sl, ml, fl, _ = model(Xt[i:i + 1].to(DEVICE), d_s, d_m, d_f, p_drop=0,
                                  active=(True, True, True), cond_mode="uncond")
            ps.append(sl.argmax(-1).item())
            pf.append(fl.cpu().numpy()[0])
    y = np.array([St[i] for i in idx])
    f = np.stack([Ft[i] for i in idx])
    return metrics_sev(y, np.array(ps)), metrics_feat(f, np.stack(pf))


def run_method(data, holdout, method, epochs, bs, lr, seed, eval_eps):
    """method: base | dann；两者都用按队列归一化。返回留出队列的检查点曲线与最终指标。"""
    src = [c for c in COHORTS if c != holdout]
    # 按队列各自统计量归一化（只用无标签输入信息）
    Xs, Ss, Ms, Fs, Ds = [], [], [], [], []
    dom_id = {c: i for i, c in enumerate(src)}
    for c in src:
        d = data[c]
        flat = int(np.prod(d["joints"].shape[1:]))
        jm = d["joints"].reshape(-1, flat).mean(0)
        js = d["joints"].reshape(-1, flat).std(0) + 1e-5
        Xs.append((d["joints"].reshape(len(d["joints"]), -1) - jm) / js)
        fm = d["feat"].mean(0); fs = d["feat"].std(0) + 1e-5
        Fs.append((d["feat"] - fm) / fs)
        Ss.append(d["sev"]); Ms.append(d["med"])
        Ds.append(np.full(len(d["joints"]), dom_id[c]))
    # 留出队列：用其自身统计量归一化（无标签信息）
    d = data[holdout]
    flat = int(np.prod(d["joints"].shape[1:]))
    jm = d["joints"].reshape(-1, flat).mean(0)
    js = d["joints"].reshape(-1, flat).std(0) + 1e-5
    Xh = (d["joints"].reshape(len(d["joints"]), -1) - jm) / js
    fm = d["feat"].mean(0); fs = d["feat"].std(0) + 1e-5
    Fh = (d["feat"] - fm) / fs

    X = np.concatenate(Xs); S = np.concatenate(Ss); M = np.concatenate(Ms)
    Ft = np.concatenate(Fs); D = np.concatenate(Ds)
    Xt = torch.tensor(X, dtype=torch.float32)
    St = torch.tensor(S, dtype=torch.long)
    Mt = torch.tensor(M, dtype=torch.long)
    Ftt = torch.tensor(Ft, dtype=torch.float32)
    Dm = torch.tensor(D, dtype=torch.long)
    dl = DataLoader(TensorDataset(Xt, St, Mt, Ftt, Dm), batch_size=bs, shuffle=True)

    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
    dom_head = DomainHead(64, len(src)).to(DEVICE) if method == "dann" else None
    params = list(model.parameters()) + (list(dom_head.parameters()) if dom_head else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    eval_at = set(int(x) for x in eval_eps.split(",") if x.strip())

    hidx = list(range(len(Xh)))
    Xth = torch.tensor(Xh, dtype=torch.float32)
    Sth = torch.tensor(d["sev"], dtype=torch.long)
    Fth = torch.tensor(Fh, dtype=torch.float32)

    for ep in range(epochs):
        model.train()
        if dom_head:
            dom_head.train()
        lamb = (ep / max(epochs // 2, 1)) if method == "dann" else 0.0
        lamb = min(lamb, 1.0)
        for xb, sb, mb, fb, db in dl:
            xb, sb, mb, fb, db = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE), db.to(DEVICE)
            z = model.encoder(xb.reshape(xb.size(0), 30, 17, 3))
            sl = model.sev_head(z)
            ml = model.med_head(z).squeeze(-1)
            fl = model.feat_head(z)
            cond = model.condition(z, torch.where(sb >= 0, sb, torch.full_like(sb, 4)),
                                   torch.where(mb >= 0, mb, torch.full_like(mb, 2)),
                                   torch.zeros_like(fb), p_drop=0.1, training=True,
                                   active=(True, True, True))
            t = torch.randint(0, 1000, (xb.size(0),), device=DEVICE)
            noise = torch.randn_like(xb)
            at = alphas[t].view(-1, 1)
            xt = at.sqrt() * xb + (1 - at).sqrt() * noise
            l_diff = F.mse_loss(model.denoiser(xt, t, cond), noise)
            svalid, mvalid = sb >= 0, mb >= 0
            l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
            l_med = (F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float())
                     if mvalid.any() else 0.0)
            l_feat = F.smooth_l1_loss(fl, fb)
            loss = l_diff + l_sev + l_med + l_feat
            if dom_head:
                l_dom = F.cross_entropy(dom_head(z, lamb), db)
                loss = loss + 0.1 * l_dom
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if (ep + 1) in eval_at:
            model.eval()
            ms, mf = eval_windows(model, Xth, Sth, Fth, hidx)
            print(f"CURVE ep={ep+1} sevF1={ms['f1']:.4f} sevKappa={ms['kappa']:.4f} "
                  f"featMAE={mf['mae']:.4f} featRHO={mf['rho']:.4f}", flush=True)
    model.eval()
    ms, mf = eval_windows(model, Xth, Sth, Fth, hidx)
    return ms, mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-eps", default="30,40,50")
    ap.add_argument("--holdouts", nargs="+", default=COHORTS)
    args = ap.parse_args()

    data = load_data()
    rows = []
    for h in args.holdouts:
        for method in ("base", "dann"):
            ms, mf = run_method(data, h, method, args.epochs, args.bs, args.lr,
                                args.seed, args.eval_eps)
            rows.append((h, method, ms, mf))
            print(f"RESULT holdout={h} method={method} "
                  f"sevF1={ms['f1']:.4f} sevKappa={ms['kappa']:.4f} "
                  f"featMAE={mf['mae']:.4f} featRHO={mf['rho']:.4f}", flush=True)

    print("\n=== P4 汇总（留出队列窗级） ===")
    print("| holdout | method | sevF1 | sevKappa | featMAE | featRHO |")
    print("|---|---|---:|---:|---:|---:|")
    for h, method, ms, mf in rows:
        print(f"| {h} | {method} | {ms['f1']:.4f} | {ms['kappa']:.4f} | "
              f"{mf['mae']:.4f} | {mf['rho']:.4f} |")


if __name__ == "__main__":
    main()
