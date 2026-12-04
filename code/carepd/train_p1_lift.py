# -*- coding: utf-8 -*-
"""基线抬升对照（与 train_p1.py 同协议：同折、同归一化、同评估、同 50 轮）。

变体：
  --bal      严重度类均衡采样（WeightedRandomSampler，逆频率 + 上限截断）
  --ord      序数头（累积阈值 P(y>k)，4 类概率由差值得到），替代 4 路交叉熵
  --enc deep 更深编码器（时空各 3 层 + 时间维注意力池化，d 保持 64 以复用 fuse）

不改动 train_p1.py，参照基线仍是 p1_pdgam_6fold_seed*。
"""
import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import train_p1 as base

DEVICE = base.DEVICE


class DeepEncoder(nn.Module):
    """同维度、更深 + 注意力池化；输出仍为 d 维，可复用原 fuse。"""

    def __init__(self, d=64, layers=3):
        super().__init__()
        self.joint_emb = nn.Linear(3, d)
        self.spatial = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)
        self.temporal_pos = base.PositionalEncoding(d, 64)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)
        self.att = nn.Linear(d, 1)

    def forward(self, x):
        B, T, J, _ = x.shape
        h = self.joint_emb(x).reshape(B * T, J, -1)
        h = self.spatial(h).mean(dim=1).reshape(B, T, -1)
        h = self.temporal(self.temporal_pos(h))
        w = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
        return (h * w).sum(dim=1)


class LiftModel(base.MultiTaskDiffusion):
    def __init__(self, xdim, ord_head=False, enc="base", cdim=64, n_feat=15):
        super().__init__(xdim=xdim, cdim=cdim, n_feat=n_feat)
        self.ord = ord_head
        if ord_head:
            self.sev_head = nn.Linear(64, 3)          # 三个累积阈值
        if enc == "deep":
            self.encoder = DeepEncoder()

    @staticmethod
    def ord_logprobs(thr):
        """把 3 个阈值 logits 变成 4 类的 log 概率。

        P(y>0) >= P(y>1) >= P(y>2) 必须递减，故用 cummin 保证单调。
        """
        q = torch.sigmoid(thr)
        q = torch.cummin(q, dim=1).values             # q0 >= q1 >= q2
        p = torch.stack([1 - q[:, 0], q[:, 0] - q[:, 1],
                         q[:, 1] - q[:, 2], q[:, 2]], dim=1).clamp_min(1e-7)
        return torch.log(p)

    def forward(self, x, sev, med, feat, p_drop=0.1, active=(True, True, True), cond_mode="teacher"):
        B = x.size(0)
        z = self.encoder(x.reshape(B, 30, 17, 3))
        if self.ord:
            thr = self.sev_head(z)                    # 三个累积阈值 logits
            self.last_thr = thr                       # 供 CORAL 二值损失使用
            sl = self.ord_logprobs(thr)               # 4 类 log 概率，供评估侧 argmax/softmax
        else:
            sl = self.sev_head(z)
        med_logit = self.med_head(z).squeeze(-1)
        feat_pred = self.feat_head(z)
        if cond_mode == "teacher":
            c_sev, c_med, c_feat = sev, med, feat
        elif cond_mode == "uncond":
            c_sev = torch.full((B,), 4, dtype=torch.long, device=z.device)
            c_med = torch.full((B,), 2, dtype=torch.long, device=z.device)
            c_feat = torch.zeros_like(feat)
        else:
            raise ValueError(cond_mode)
        cond = self.condition(z, c_sev, c_med, c_feat, p_drop,
                              training=self.training, active=active,
                              p_uncond=getattr(self, "p_uncond", 0.0))
        return sl, med_logit, feat_pred, cond


def make_sampler(sev_tr, cap):
    """按严重度类别逆频率采样；无标签样本给中位权重。"""
    cls = sev_tr[sev_tr >= 0]
    cnt = np.bincount(cls, minlength=4).astype(float)
    cnt[cnt == 0] = 1.0
    w = np.array([1.0 / cnt[c] if c >= 0 else 0.0 for c in sev_tr], dtype=np.float64)
    w[w == 0] = np.median(w[w > 0]) if (w > 0).any() else 1.0
    w = w / w.mean()
    w = np.clip(w, 1e-3, cap)
    return WeightedRandomSampler(torch.as_tensor(w), num_samples=len(w), replacement=True)


def coral_loss(thr, target):
    """CORAL：对 K-1 个累积阈值做二值监督，数值稳定，避免 NLL 自毁。"""
    K = thr.size(1)
    tg = (target.unsqueeze(1) > torch.arange(K, device=thr.device).unsqueeze(0)).float()
    return F.binary_cross_entropy_with_logits(thr, tg)


def train_one_fold(cohort, fold, args, data):
    joints, sev, med, feat, subj, walks_all = data
    with open(base.fold_file(cohort, args.folds), "rb") as f:
        folds = pickle.load(f)
    split = folds[fold]
    tr = np.isin(subj, np.array(split["train"], dtype=str))
    te = np.isin(subj, np.array(split["eval"], dtype=str))
    if tr.sum() < 10 or te.sum() < 1:
        return None

    flat_dim = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat_dim).mean(0)
    js = joints[tr].reshape(-1, flat_dim).std(0) + 1e-5
    fm = feat[tr].mean(0)
    fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs
    Xt = torch.tensor(X, dtype=torch.float32)
    St = torch.tensor(sev, dtype=torch.long)
    Mt = torch.tensor(med, dtype=torch.long)
    Ft = torch.tensor(Fn, dtype=torch.float32)

    tr_idx = np.where(tr)[0]
    ds = TensorDataset(Xt[tr_idx], St[tr_idx], Mt[tr_idx], Ft[tr_idx])
    if args.bal:
        sampler = make_sampler(sev[tr_idx], args.bal_cap)
        dl = DataLoader(ds, batch_size=args.bs, sampler=sampler, drop_last=False)
    else:
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=False)

    model = LiftModel(xdim=X.shape[1], ord_head=args.ord, enc=args.enc).to(DEVICE)
    model.p_uncond = args.p_uncond
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)
    model.train()

    def run_eval():
        model.eval()
        preds = {k: [] for k in ("sev", "med", "feat")}
        gts = {k: [] for k in ("sev", "med", "feat")}
        med_prob, sev_prob, walks = [], [], []
        with torch.no_grad():
            for i in np.where(te)[0]:
                xb = Xt[i:i + 1].to(DEVICE)
                dummy_s = torch.tensor([4], device=DEVICE)
                dummy_m = torch.tensor([2], device=DEVICE)
                dummy_f = torch.zeros((1, Fn.shape[1]), device=DEVICE)
                sl, ml, fl, cond = model(xb, dummy_s, dummy_m, dummy_f, p_drop=0,
                                         active=args.active, cond_mode="uncond")
                preds["sev"].append(sl.argmax(-1).item())
                preds["med"].append((ml.item() > 0))
                preds["feat"].append(fl.cpu().numpy()[0])
                gts["sev"].append(sev[i])
                gts["med"].append(med[i])
                gts["feat"].append(Fn[i])
                med_prob.append(float(torch.sigmoid(ml).item()))
                sev_prob.append(torch.softmax(sl, -1).cpu().numpy()[0])
                walks.append(str(walks_all[i]))
        out = {"subject": subj[te], "walk": np.array(walks),
               "med_prob": np.array(med_prob), "sev_prob": np.stack(sev_prob),
               "feat_raw": feat[te], "med_true": med[te], "sev_true": sev[te]}
        if np.array(gts["sev"]).min() >= 0:
            out["sev"] = (np.array(gts["sev"]), np.array(preds["sev"]))
        if np.array(gts["med"]).min() >= 0:
            out["med"] = (np.array(gts["med"]), np.array(preds["med"]))
        out["feat"] = (np.stack(gts["feat"]), np.stack(preds["feat"]))
        return out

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
            print(f"  fold {fold} ep {ep+1}/{args.epochs} loss {loss.item():.4f}", flush=True)
    return run_eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["PD-GaM"])
    ap.add_argument("--folds", choices=["6fold", "loso"], default="6fold")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--w-sev", type=float, default=1.0)
    ap.add_argument("--w-med", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=0.5)
    ap.add_argument("--p-uncond", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bal", action="store_true", help="严重度类均衡采样")
    ap.add_argument("--bal-cap", type=float, default=8.0, help="采样权重上限（相对均值）")
    ap.add_argument("--ord", action="store_true", help="序数严重度头")
    ap.add_argument("--enc", choices=["base", "deep"], default="base")
    ap.add_argument("--tag", default="lift", help="预测文件后缀，用于区分变体")
    ap.add_argument("--max-folds", type=int, default=0, help="仅跑前 N 折（冒烟用，0=全部）")
    args = ap.parse_args()
    args.active = (args.w_sev > 0, args.w_med > 0, args.w_feat > 0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for cohort in args.cohorts:
        d = np.load(os.path.join(base.PROC, f"{cohort}.npz"))
        data = (d["joints"], d["severity"], d["medication"], d["feat"],
                d["subject"], d["walk"])
        results = []
        with open(base.fold_file(cohort, args.folds), "rb") as f:
            nfolds = len(pickle.load(f))
        for fold in range(1, nfolds + 1):
            if args.max_folds and fold > args.max_folds:
                break
            r = train_one_fold(cohort, fold, args, data)
            if r is not None:
                results.append(r)
        print(f"=== {cohort} {args.folds} folds={len(results)} | bal={args.bal} "
              f"ord={args.ord} enc={args.enc} ===")
        wy = np.concatenate([r["sev"][0] for r in results])
        wp = np.concatenate([r["sev"][1] for r in results])
        print("severity_window", base.metrics_sev(wy, wp))
        ys = np.concatenate([base.subject_vote(*r["sev"], r["subject"])[0] for r in results])
        ps = np.concatenate([base.subject_vote(*r["sev"], r["subject"])[1] for r in results])
        print("severity", base.metrics_sev(ys, ps))
        wy2 = np.concatenate([r["feat"][0] for r in results])
        wp2 = np.concatenate([r["feat"][1] for r in results])
        print("features_window", base.metrics_feat(wy2, wp2))

        tag = f"_{args.tag}" if args.tag else ""
        op = os.path.join(base.RES_DIR, f"preds_{cohort}_{args.folds}_seed{args.seed}{tag}.npz")
        np.savez_compressed(
            op,
            subject=np.concatenate([r["subject"] for r in results]),
            walk=np.concatenate([r["walk"] for r in results]),
            med_prob=np.concatenate([r["med_prob"] for r in results]),
            med_true=np.concatenate([r["med_true"] for r in results]),
            sev_true=np.concatenate([r["sev_true"] for r in results]),
            sev_prob=np.concatenate([r["sev_prob"] for r in results]),
            feat_raw=np.concatenate([r["feat_raw"] for r in results]),
            feat_pred=np.concatenate([r["feat"][1] for r in results]),
            feat_true=np.concatenate([r["feat"][0] for r in results]),
        )
        print("saved preds", op, flush=True)


if __name__ == "__main__":
    main()
