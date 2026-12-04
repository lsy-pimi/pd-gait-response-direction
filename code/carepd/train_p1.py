"""P1: 三任务扩散模型（严重度 / 服药状态 / 连续步态特征）主实验。

指标：分类 Acc / F1 / Kappa；回归 MAE / Spearman's rho。
划分：官方按受试者 fold（6-fold 或 LOSO），绝不使用 f_test 作为生成条件。
"""
import paths as _paths
import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score

DATA = str(_paths.DATA)
FOLD_DIR = os.path.join(DATA, "folds", "UPDRS_Datasets")
PROC = os.path.join(DATA, "processed")
RES_DIR = str(_paths.RES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fold_file(cohort, kind):
    if kind == "loso":
        n = {"PD-GaM": 30, "BMCLab": 23, "3DGait": 43, "T-SDU-PD": 14}[cohort]
        return os.path.join(FOLD_DIR, f"{cohort}_{n}fold_participants.pkl")
    return os.path.join(FOLD_DIR, f"{cohort}_6fold_participants.pkl")


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d // 2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)


class SharedEncoder(nn.Module):
    def __init__(self, d=64, layers=2):
        super().__init__()
        self.joint_emb = nn.Linear(3, d)
        self.spatial = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)
        self.temporal_pos = PositionalEncoding(d, 256)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True), layers)

    def forward(self, x):
        # x [B,T,J,3]
        B, T, J, _ = x.shape
        h = self.joint_emb(x).reshape(B * T, J, -1)
        h = self.spatial(h).mean(dim=1).reshape(B, T, -1)
        h = self.temporal(self.temporal_pos(h))
        return h.mean(dim=1)


class Denoiser(nn.Module):
    def __init__(self, xdim, cdim, hidden=512):
        super().__init__()
        self.t_emb = nn.Linear(1, 32)
        self.net = nn.Sequential(
            nn.Linear(xdim + cdim + 32, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, xdim),
        )

    def forward(self, x, t, cond):
        te = self.t_emb(t.unsqueeze(-1).float() / 1000.0)
        return self.net(torch.cat([x, cond, te], dim=-1))


class MultiTaskDiffusion(nn.Module):
    def __init__(self, xdim=1530, d=64, cdim=64, n_sev=4, n_feat=15):
        super().__init__()
        self.encoder = SharedEncoder(d)
        self.sev_head = nn.Linear(d, n_sev)
        self.med_head = nn.Linear(d, 1)
        self.feat_head = nn.Linear(d, n_feat)
        self.sev_emb = nn.Embedding(n_sev + 1, 24)      # 4 为 MISSING
        self.med_emb = nn.Embedding(3, 8)                # 2 为 MISSING
        self.feat_proj = nn.Linear(n_feat, 16)
        self.missing_feat = nn.Parameter(torch.zeros(16))
        self.fuse = nn.Sequential(nn.Linear(d + 24 + 8 + 16, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.denoiser = Denoiser(xdim, cdim)

    def condition(self, z, sev, med, feat, p_drop=0.1, training=False,
                  active=(True, True, True), p_uncond=0.0):
        """构造扩散条件。
        - p_drop: 每个任务独立退化为「缺失 token」的概率（与评估 uncond 的 token 完全一致）
        - p_uncond: 整个样本所有任务一起退化为无条件（CFG 式），用于对齐 train/eval 分布
        - p_zdrop: 训练时把 z 从条件中置零的概率（默认 0）。z 是真实窗口的编码，等于把 x0
          泄漏给 denoiser；若要做反事实生成，需 p_zdrop>0 让模型学会只凭任务 code 去噪。
        关键：退化必须用 sev_emb[4]/med_emb[2]/missing_feat 这些真实缺失 token，
        不能乘 0 —— 乘 0 得到的向量评估时永远不出现，造成 train/eval 分布不一致。
        """
        B = z.size(0)
        dev = z.device
        pz = getattr(self, "p_zdrop", 0.0)
        if training and pz > 0:
            z = z * (torch.rand(B, 1, device=dev) >= pz).float()
        sev_miss = self.sev_emb.weight[4].expand(B, -1)
        med_miss = self.med_emb.weight[2].expand(B, -1)
        feat_miss = self.missing_feat.expand(B, -1)
        sev_e = self.sev_emb(sev)
        med_e = self.med_emb(med)
        feat_e = torch.where(feat.abs().sum(-1, keepdim=True) > 0,
                             self.feat_proj(feat), feat_miss)
        if not active[0]:
            sev_e = sev_miss
        if not active[1]:
            med_e = med_miss
        if not active[2]:
            feat_e = feat_miss
        if training:
            if p_uncond > 0:
                all_mask = (torch.rand(B, 1, device=dev) < p_uncond)
                sev_e = torch.where(all_mask, sev_miss, sev_e)
                med_e = torch.where(all_mask, med_miss, med_e)
                feat_e = torch.where(all_mask, feat_miss, feat_e)
            if p_drop > 0:
                for i, (miss,) in enumerate(((sev_miss,), (med_miss,), (feat_miss,))):
                    m = (torch.rand(B, 1, device=dev) < p_drop)
                    if i == 0:
                        sev_e = torch.where(m, miss, sev_e)
                    elif i == 1:
                        med_e = torch.where(m, miss, med_e)
                    else:
                        feat_e = torch.where(m, miss, feat_e)
        return self.fuse(torch.cat([z, sev_e, med_e, feat_e], dim=-1))

    def forward(self, x, sev, med, feat, p_drop=0.1, active=(True, True, True), cond_mode="teacher"):
        """cond_mode:
        - teacher: 用传入的真实训练标签作为扩散条件（训练阶段，合法）
        - uncond : 所有任务条件用缺失 token（评估阶段，避免模型与自己对话形成自证循环）
        任务预测头始终只读 z，不读 cond，因此 uncond 不会削弱分类能力。
        """
        B = x.size(0)
        z = self.encoder(x.reshape(B, -1, 17, 3))
        sev_logit = self.sev_head(z)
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
        return sev_logit, med_logit, feat_pred, cond


def qsample(model, x, cond, steps=100):
    device = x.device
    betas = torch.linspace(1e-4, 0.02, 1000, device=device)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    idx = torch.linspace(0, 999, steps).long()
    ab_s = ab[idx]
    x_t = torch.randn_like(x)
    for i in range(steps - 1, -1, -1):
        a = ab_s[i]
        eps = model.denoiser(x_t, torch.full((x.size(0),), float(idx[i]), device=device), cond)
        x_t = (x_t - (1 - a).sqrt() * eps) / a.sqrt()
        if i > 0:
            x_t = x_t + (1 - ab_s[i - 1]).sqrt() * torch.randn_like(x)
    return x_t


def pcgrad_step(losses, model, opt, max_grad_norm=1.0):
    """PCGrad: 对每个任务的梯度，若与另一任务梯度点积为负则投影消除冲突。"""
    params = [p for p in model.parameters() if p.requires_grad]
    grads = []
    for i, loss in enumerate(losses):
        if isinstance(loss, float) or loss == 0:
            grads.append(None)
            continue
        g = torch.autograd.grad(loss, params, retain_graph=(i < len(losses) - 1), allow_unused=True)
        grads.append([gi if gi is not None else torch.zeros_like(p) for gi, p in zip(g, params)])
    active = [g for g in grads if g is not None]
    for i in range(len(active)):
        for j in range(len(active)):
            if i == j:
                continue
            dot = sum((a * b).sum() for a, b in zip(active[i], active[j]))
            if dot < 0:
                norm = sum((b * b).sum() for b in active[j])
                if norm > 0:
                    active[i] = [a - (dot / norm) * b for a, b in zip(active[i], active[j])]
    total = None
    for g in active:
        if total is None:
            total = g
        else:
            total = [t + gi for t, gi in zip(total, g)]
    if total is None:
        return
    for p, g in zip(params, total):
        p.grad = g
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    opt.step()


def train_one_fold(cohort, fold, args, data):
    joints, sev, med, feat, subj, walks_all = data
    with open(fold_file(cohort, args.folds), "rb") as f:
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
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=False)
    model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
    model.p_uncond = args.p_uncond
    eval_at = set(int(x) for x in getattr(args, "eval_epochs", "").split(",") if x.strip())
    ckpts = {}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
    alphas = (1 - betas).cumprod(0)

    model.train()

    def run_eval():
        """评估折内全部测试窗口；全程无条件 token，绝不使用测试标签/特征作条件。"""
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
            # 损失只对有标签的样本计算（-1 目标进入 CE/BCE 会污染梯度）
            svalid = sb >= 0
            mvalid = mb >= 0
            l_sev = F.cross_entropy(sl[svalid], sb[svalid]) if svalid.any() else 0.0
            l_med = (F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float())
                     if mvalid.any() else 0.0)
            l_feat = F.smooth_l1_loss(fl[valid_f], fb[valid_f]) if valid_f.any() else 0.0
            loss = l_diff + args.w_sev * l_sev + args.w_med * l_med + args.w_feat * l_feat
            opt.zero_grad()
            if args.pcgrad and sum(isinstance(x, torch.Tensor) for x in (l_sev, l_med, l_feat)) > 1:
                pcgrad_step([l_diff,
                             args.w_sev * l_sev if isinstance(l_sev, torch.Tensor) else 0.0,
                             args.w_med * l_med if isinstance(l_med, torch.Tensor) else 0.0,
                             args.w_feat * l_feat if isinstance(l_feat, torch.Tensor) else 0.0],
                            model, opt)
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        if (ep + 1) % 10 == 0:
            print(f"  fold {fold} ep {ep+1}/{args.epochs} loss {loss.item():.4f}", flush=True)
        if (ep + 1) in eval_at:
            r = run_eval()
            ckpts[ep + 1] = (r.get("sev"), r.get("feat"))
            parts = [f"EVAL fold={fold} ep={ep+1}"]
            if "sev" in r:
                parts.append(f"sevF1={metrics_sev(*r['sev'])['f1']:.4f}")
            if "med" in r:
                parts.append(f"medF1={metrics_med(*r['med'])['f1']:.4f}")
            mf = metrics_feat(*r["feat"])
            parts.append(f"featMAE={mf['mae']:.4f} featRHO={mf['rho']:.4f}")
            print("  " + " ".join(parts), flush=True)
            model.train()

    out = run_eval()
    if eval_at:
        ckpts[args.epochs] = (out.get("sev"), out.get("feat"))
        out["ckpts"] = ckpts
    return out


def subject_vote(labels, preds, subjects, mode="majority"):
    us = np.unique(subjects)
    y, p = [], []
    for s in us:
        idx = subjects == s
        if mode == "mean" and labels.ndim > 1:
            y.append(labels[idx].mean(0)); p.append(preds[idx].mean(0))
            continue
        v = np.bincount(preds[idx].astype(int), minlength=max(int(labels.max()) + 1, 2)).argmax()
        y.append(int(np.bincount(labels[idx].astype(int)).argmax()))
        p.append(int(v))
    return np.array(y), np.array(p)


def metrics_sev(y, p):
    return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro", zero_division=0),
                kappa=cohen_kappa_score(y, p))


def metrics_med(y, p):
    return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, pos_label=1, zero_division=0),
                kappa=cohen_kappa_score(y, p))


def metrics_feat(y, p):
    mae = float(np.mean(np.abs(y - p)))
    rhos = [spearmanr(y[:, i], p[:, i]).statistic if len(np.unique(y[:, i])) > 1 else 0.0 for i in range(y.shape[1])]
    return dict(mae=mae, rho=float(np.nanmean(rhos)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["BMCLab"])
    ap.add_argument("--folds", choices=["6fold", "loso"], default="6fold")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--w-sev", type=float, default=1.0)
    ap.add_argument("--w-med", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=0.5)
    ap.add_argument("--pcgrad", action="store_true")
    ap.add_argument("--p-uncond", type=float, default=0.0,
                    help="训练时整个样本所有任务退化为无条件token的概率；对齐评估分布用0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-epochs", default="",
                    help="逗号分隔 epoch 列表（如 15,20,25,30）；在这些 epoch 训练后做检查点评估，用于收敛曲线")
    ap.add_argument("--save-pred", action="store_true", help="保存测试折逐窗预测，供配对分析")
    args = ap.parse_args()
    args.active = (args.w_sev > 0, args.w_med > 0, args.w_feat > 0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for cohort in args.cohorts:
        d = np.load(os.path.join(PROC, f"{cohort}.npz"))
        data = (d["joints"], d["severity"], d["medication"], d["feat"],
                d["subject"], d["walk"])
        results = []
        with open(fold_file(cohort, args.folds), "rb") as f:
            nfolds = len(pickle.load(f))
        for fold in range(1, nfolds + 1):
            r = train_one_fold(cohort, fold, args, data)
            if r is not None:
                results.append(r)
        print(f"=== {cohort} {args.folds} folds={len(results)} ===")
        if results and "sev" in results[0]:
            wy = np.concatenate([r["sev"][0] for r in results])
            wp = np.concatenate([r["sev"][1] for r in results])
            print("severity_window", metrics_sev(wy, wp))
            ys = np.concatenate([subject_vote(*r["sev"], r["subject"])[0] for r in results])
            ps = np.concatenate([subject_vote(*r["sev"], r["subject"])[1] for r in results])
            print("severity", metrics_sev(ys, ps))
        if results and "med" in results[0]:
            wy = np.concatenate([r["med"][0] for r in results])
            wp = np.concatenate([r["med"][1] for r in results])
            print("medication_window", metrics_med(wy, wp))
            ys = np.concatenate([subject_vote(*r["med"], r["subject"])[0] for r in results])
            ps = np.concatenate([subject_vote(*r["med"], r["subject"])[1] for r in results])
            print("medication", metrics_med(ys, ps))
        if results:
            wy = np.concatenate([r["feat"][0] for r in results])
            wp = np.concatenate([r["feat"][1] for r in results])
            print("features_window", metrics_feat(wy, wp))

        # 收敛曲线：跨折池化的逐 epoch 指标（与主表同口径）
        ckpts_all = [r.get("ckpts", {}) for r in results]
        if any(ckpts_all):
            eps = sorted(set().union(*[set(c) for c in ckpts_all if c]))
            for ep in eps:
                sev_t = [c[ep][0] for c in ckpts_all if c.get(ep) and c[ep][0] is not None]
                feat_t = [c[ep][1] for c in ckpts_all if c.get(ep) and c[ep][1] is not None]
                if not feat_t:
                    continue
                fy = np.concatenate([t[0] for t in feat_t])
                fp = np.concatenate([t[1] for t in feat_t])
                mf = metrics_feat(fy, fp)
                line = (f"CURVE ep={ep} featMAE={mf['mae']:.4f} featRHO={mf['rho']:.4f}")
                if sev_t:
                    sy = np.concatenate([t[0] for t in sev_t])
                    sp = np.concatenate([t[1] for t in sev_t])
                    ms = metrics_sev(sy, sp)
                    line += f" sevF1={ms['f1']:.4f} sevKappa={ms['kappa']:.4f}"
                print(line, flush=True)

        if args.save_pred and results:
            op = os.path.join(RES_DIR, f"preds_{cohort}_{args.folds}_seed{args.seed}.npz")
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
            print("saved preds", op)
            ys = np.concatenate([subject_vote(*r["feat"], r["subject"], mode="mean")[0] for r in results])
            ps = np.concatenate([subject_vote(*r["feat"], r["subject"], mode="mean")[1] for r in results])
            print("features", metrics_feat(ys, ps))


if __name__ == "__main__":
    main()
