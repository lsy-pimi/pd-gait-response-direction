# -*- coding: utf-8 -*-
"""三任务扩散框架接在「官方预训练表示」之上（冻结编码器 + 线性投影）。

与 train_p1 的唯一差别：z 不再由自训练 SharedEncoder 从关节序列编码，而是用
官方图片段（MotionBERT, CARE-PD 官方 dims + 官方 H3.6M 权重）冻结提取的
17×512 时间平均特征，经一层线性投影到 64 维。扩散目标仍是原始窗口 x0。

用法：
  python train_p1_pre.py --cohort BMCLab --folds 6fold --epochs 50 --seed 0
"""
import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_p1 import (PROC, DEVICE, fold_file, metrics_sev, metrics_med,
                      metrics_feat, subject_vote, MultiTaskDiffusion, PositionalEncoding)

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")
VIEW = "side_right"   # 官方两视角中侧视对步态更敏感（probe 验证：0.42 vs 0.19）


class PreRepDiffusion(MultiTaskDiffusion):
    """把 encoder 换成「冻结特征 -> 线性投影」，其余结构完全不变。

    zdim=None 时退化为「同样的架构但在 win90 上自训练编码器」的对照。
    """

    def __init__(self, xdim, zdim, d=64, cdim=64, n_sev=4, n_feat=15, n_frames=90):
        super().__init__(xdim, d, cdim, n_sev, n_feat)
        self.n_frames = n_frames
        self.use_pre = zdim is not None
        if self.use_pre:
            self.proj = nn.Linear(zdim, d)
            self.encoder = None   # 不再使用关节编码器

    def forward(self, x, z_in, sev, med, feat, p_drop=0.1,
                active=(True, True, True), cond_mode="teacher"):
        B = x.size(0)
        if self.use_pre:
            z = self.proj(z_in)
        else:
            z = self.encoder(x.reshape(B, self.n_frames, 17, 3))
        sev_logit = self.sev_head(z)
        med_logit = self.med_head(z).squeeze(-1)
        feat_pred = self.feat_head(z)
        if cond_mode == "teacher":
            c_sev, c_med, c_feat = sev, med, feat
        else:
            c_sev = torch.full((B,), 4, dtype=torch.long, device=z.device)
            c_med = torch.full((B,), 2, dtype=torch.long, device=z.device)
            c_feat = torch.zeros_like(feat)
        cond = self.condition(z, c_sev, c_med, c_feat, p_drop,
                              training=self.training, active=active,
                              p_uncond=getattr(self, "p_uncond", 0.0))
        return sev_logit, med_logit, feat_pred, cond


def run(cohort, folds_kind, epochs, seed, out_dir, bs=64, lr=1e-3,
        w_sev=1.0, w_med=1.0, w_feat=1.0, pdrop=0.1, p_uncond=0.1, use_pre=True):
    d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
    joints, sev, med, feat, subj = (d["joints"], d["severity"], d["medication"],
                                    d["feat"], d["subject"])
    tag = VIEW if use_pre else "own"
    if use_pre:
        Z = np.load(os.path.join(CACHE, f"{cohort}_motionbert_{VIEW}.npy")).astype(np.float32)
        assert len(Z) == len(joints), (Z.shape, joints.shape)
    else:
        Z = np.zeros((len(joints), 1), dtype=np.float32)
    with open(fold_file(cohort, folds_kind), "rb") as f:
        folds = pickle.load(f)

    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    X = joints.reshape(len(joints), -1).astype(np.float32)
    jm, js = X.mean(0), X.std(0) + 1e-5
    X = (X - jm) / js
    fm, fs = feat.mean(0), feat.std(0) + 1e-5
    Fn = (feat - fm) / fs
    zm, zs = Z.mean(0), Z.std(0) + 1e-5
    Z = (Z - zm) / zs

    Xt = torch.tensor(X, device=DEVICE)
    Zt = torch.tensor(Z, device=DEVICE)
    St = torch.tensor(sev, dtype=torch.long, device=DEVICE)
    Mt = torch.tensor(med, dtype=torch.long, device=DEVICE)
    Ft = torch.tensor(Fn, dtype=torch.float32, device=DEVICE)

    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)

    G, P, SU = [], [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        model = PreRepDiffusion(xdim=X.shape[1], zdim=(Z.shape[1] if use_pre else None)).to(DEVICE)
        if not use_pre:
            # 对照：自训练编码器的位置编码需要覆盖 90 帧
            model.encoder.temporal_pos = PositionalEncoding(64, 128).to(DEVICE)
        model.p_uncond = p_uncond
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        tr_idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), bs):
                idx = perm[b0:b0 + bs]
                xb, zb = Xt[idx], Zt[idx]
                sb, mb, fb = St[idx], Mt[idx], Ft[idx]
                s_in = torch.where(sb >= 0, sb, torch.full_like(sb, 4))
                m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
                valid_f = (fb.abs().sum(-1) > 0)
                f_in = torch.zeros_like(fb); f_in[valid_f] = fb[valid_f]
                sl, ml, fl, cond = model(xb, zb, s_in, m_in, f_in,
                                         p_drop=pdrop, cond_mode="teacher")
                t = torch.randint(0, 1000, (xb.size(0),), device=DEVICE)
                noise = torch.randn_like(xb)
                at = alphas[t].view(-1, 1)
                eps = model.denoiser(at.sqrt() * xb + (1 - at).sqrt() * noise, t, cond)
                l_diff = F.mse_loss(eps, noise)
                svalid, mvalid = sb >= 0, mb >= 0
                l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
                l_med = F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float()) \
                    if mvalid.any() else 0.0
                l_feat = F.smooth_l1_loss(fl[valid_f], fb[valid_f]) if valid_f.any() else 0.0
                loss = l_diff + w_sev * l_sev + w_med * l_med + w_feat * l_feat
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            ps, pm, pf = [], [], []
            for b0 in range(0, len(te_idx), 128):
                idx = te_idx[b0:b0 + 128]
                sl, ml, fl, _ = model(Xt[idx], Zt[idx],
                                      torch.full((len(idx),), 4, device=DEVICE),
                                      torch.full((len(idx),), 2, device=DEVICE),
                                      torch.zeros((len(idx), feat.shape[1]), device=DEVICE),
                                      p_drop=0, cond_mode="uncond")
                ps.append(sl.argmax(-1).cpu().numpy())
                pm.append((ml.squeeze(-1) > 0).cpu().numpy())
                pf.append(fl.cpu().numpy())
        P.append(np.concatenate(ps)); G.append(sev[te])
        SU.append(subj[te])
        if np.concatenate(pm).dtype == bool and med[te].min() >= 0:
            pass
    y, p, s = np.concatenate(G), np.concatenate(P), np.concatenate(SU)
    win = metrics_sev(y, p)
    sub = metrics_sev(*subject_vote(y, p, s))
    print(f"{cohort:8s} {folds_kind:6s} diffusion+pre-repr({tag}) "
          f"window F1={win['f1']:.3f} acc={win['acc']:.3f} n={len(y)} | "
          f"subject F1={sub['f1']:.3f} acc={sub['acc']:.3f}", flush=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, f"p1_pre_{cohort}_{folds_kind}_seed{seed}.npz"),
                 gt=y, pred=p, subj=s)
    return win, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="BMCLab")
    ap.add_argument("--folds", default="6fold")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", choices=["pre", "own"], default="pre",
                    help="pre=官方预训练表示；own=同架构自训练编码器（win90 对照）")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    run(args.cohort, args.folds, args.epochs, args.seed, args.out_dir,
        use_pre=(args.encoder == "pre"))


if __name__ == "__main__":
    main()


