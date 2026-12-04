# -*- coding: utf-8 -*-
"""官方预训练编码器 + 官方头超参的冻结探针（encoder probe）。

协议对齐官方 benchmark 的「预训练编码器 + 轻量探针」设置：
- 编码器冻结，只训练一层线性头（官方 classifier_hidden_dims = []）
- 超参取官方 best_params.json（BMCLab/motionbert: FocalLoss α=1 γ=2, lr 1e-4, wd 0,
  batch 128, 30 epoch；side_right 视角为 WCELoss lr 1e-3 batch 256）
- 两视角分别训练，评估时 softmax 平均（官方 combine views 的做法）
- 划分沿用本仓库的 participant 折（与表 I 一致，便于直接比较）

用法：
  python encoder_probe.py --cohort BMCLab --folds 6fold --epochs 30 --seed 0
"""
import argparse
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pretrained_encoder import (MotionBERTEncoder, time_average, OFFICIAL_ROOT)
from train_p1 import PROC, FOLD_DIR, DEVICE, metrics_sev, fold_file, subject_vote

CKPT = os.path.join(OFFICIAL_ROOT, "assets", "Pretrained_checkpoints", "motionbert", "motionbert.bin")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")


def official_head_cfg(view):
    """官方 const/const.py 中 motionbert 每个视角的搜索空间取值。"""
    if view == "backright":
        return dict(lr=1e-4, wd=0.0, bs=128, crit="focal", epochs=(10, 20, 30, 50, 70))
    return dict(lr=1e-3, wd=0.0, bs=256, crit="wce", epochs=(10, 20, 30, 50, 70))


def focal_loss(logits, target, alpha=1.0, gamma=2.0):
    ce = F.cross_entropy(logits, target, reduction="none")
    pt = torch.exp(-ce)
    return (alpha * (1 - pt) ** gamma * ce).mean()


def wce_loss(logits, target, weight=None):
    return F.cross_entropy(logits, target, weight=weight)


@torch.no_grad()
def extract(cohort, seq_len=90, views=("backright", "side_right")):
    """缓存各视角 [B,17,512] 时间平均特征（编码器冻结，可复用）。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
    joints = d["joints"].astype(np.float32)
    enc = MotionBERTEncoder(CKPT, seq_len=seq_len, device=DEVICE)
    for view in views:
        fp = os.path.join(CACHE_DIR, f"{cohort}_motionbert_{view}.npy")
        if os.path.exists(fp):
            print(f"[cache] {fp} {np.load(fp).shape}", flush=True)
            continue
        feats = []
        for b0 in range(0, len(joints), 16):
            f = enc.forward_view(joints[b0:b0 + 16], view)
            feats.append(time_average(f).cpu().numpy())
        z = np.concatenate(feats)
        np.save(fp, z)
        print(f"[feat] {fp} {z.shape}", flush=True)


def run(cohort, folds_kind, epochs, seed, out_dir):
    d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
    sev, subj = d["severity"], d["subject"]
    with open(fold_file(cohort, folds_kind), "rb") as f:
        folds = pickle.load(f)

    # 特征（两视角）
    feats = {}
    for view in ("backright", "side_right"):
        fp = os.path.join(CACHE_DIR, f"{cohort}_motionbert_{view}.npy")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"缺少特征缓存 {fp}，请先运行 --extract-only")
        feats[view] = np.load(fp)
        print(f"[cache] {view} {feats[view].shape}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gts, preds, subs = [], [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        prob_te = None
        for view in ("backright", "side_right"):
            cfg = official_head_cfg(view)
            Xtr = torch.tensor(feats[view][tr], dtype=torch.float32, device=DEVICE)
            ytr = torch.tensor(sev[tr], dtype=torch.long, device=DEVICE)
            Xte = torch.tensor(feats[view][te], dtype=torch.float32, device=DEVICE)
            head = nn.Linear(Xtr.shape[1], 4).to(DEVICE)
            opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            for ep in range(epochs):
                perm = torch.randperm(len(Xtr), device=DEVICE)
                head.train()
                for b0 in range(0, len(perm), cfg["bs"]):
                    idx = perm[b0:b0 + cfg["bs"]]
                    logit = head(Xtr[idx])
                    if cfg["crit"] == "focal":
                        loss = focal_loss(logit, ytr[idx])
                    else:
                        w = torch.bincount(ytr[idx], minlength=4).float()
                        w = (w.sum() / (4 * w.clamp(min=1)))
                        loss = wce_loss(logit, ytr[idx], w)
                    opt.zero_grad(); loss.backward(); opt.step()
            head.eval()
            with torch.no_grad():
                p = head(Xte).softmax(-1)
            prob_te = p if prob_te is None else (prob_te + p) / 2
        preds.append(prob_te.argmax(-1).cpu().numpy())
        gts.append(sev[te])
        subs.append(subj[te])

    y = np.concatenate(gts); p = np.concatenate(preds); s = np.concatenate(subs)
    win = metrics_sev(y, p)
    sub = metrics_sev(*subject_vote(y, p, s))
    print(f"{cohort:8s} {folds_kind:6s} motionbert(frozen) "
          f"window F1={win['f1']:.3f} acc={win['acc']:.3f} k={win['kappa']:.3f} | "
          f"subject F1={sub['f1']:.3f} acc={sub['acc']:.3f} k={sub['kappa']:.3f} n={len(y)}",
          flush=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, f"encoder_probe_{cohort}_{folds_kind}_seed{seed}.npz"),
                 gt=y, pred=p)
    return win, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="BMCLab")
    ap.add_argument("--folds", default="6fold")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--views", nargs="+", default=["backright", "side_right"])
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    if args.extract_only:
        extract(args.cohort, views=tuple(args.views))
        return
    run(args.cohort, args.folds, args.epochs, args.seed, args.out_dir)
    return


if __name__ == "__main__":
    main()
