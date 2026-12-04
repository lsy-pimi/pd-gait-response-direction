# -*- coding: utf-8 -*-
"""任务定义探索：multiclass / ordinal / binary 严重度，受试者隔离协议（修复版）。

与 train_p1.py 完全一致的数据/编码器/扩散目标/评估条件，仅改严重度目标的编码与损失：
  multiclass: 4 类 CE（对照）
  ordinal:    3 个累积阈值 z_k = P(y>k)，BCEWithLogits，预测 = sum(sigmoid(z_k)>0.5)
  binary:     y>=2 为正类，单点 BCE，预测阈值 0.5

每个配置在同一 official fold 上训练，评估给 window / subject 两个口径。
严格按 tr 过滤训练窗口（无泄漏），归一化只用训练折。

用法：
  python task_def_experiment.py --cohort BMCLab --folds 6fold --task ordinal --seed 0 --epochs 50
"""
import os
import sys
import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_p1 import (fold_file, PROC, DEVICE, metrics_sev, metrics_med,
                      metrics_feat, MultiTaskDiffusion)


def remap_labels(sev, task):
    """返回 (标签数组, 类别数, 损失类型)。保留 -1 为缺失。"""
    if task == "multiclass":
        return sev.copy(), 4, "ce"
    if task == "binary":
        out = np.where(sev >= 2, 1, sev).astype(int)  # 0,1 -> 0; >=2 -> 1(含原3)
        out[sev < 0] = -1
        return out, 2, "bce"
    if task == "ordinal":
        return sev.copy(), 4, "ordinal"  # 损失在训练循环里按累积阈值构造
    raise ValueError(task)


def run(cohort, folds, task, seed, epochs, diff_weight=1.0):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    joints, sev0, med, feat, subj, walks_all = (
        d["joints"], d["severity"], d["medication"], d["feat"], d["subject"], d["walk"])
    sev, n_cls, loss_type = remap_labels(sev0, task)
    # ordinal 用 3 个累积阈值 logits；sev_emb 仍按 4 类+missing 构造（条件词表不变）
    n_head = 3 if task == "ordinal" else n_cls
    with open(fold_file(cohort, folds), "rb") as f:
        fold_dict = pickle.load(f)
    flat = int(np.prod(joints.shape[1:]))
    tr_all = np.zeros(len(sev), bool)
    for k in fold_dict:
        tr_all |= np.isin(subj, np.array(fold_dict[k]["train"], dtype=str))
    jm = joints[tr_all].reshape(-1, flat).mean(0)
    js = joints[tr_all].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr_all].mean(0)
    fs = feat[tr_all].std(0) + 1e-5
    X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32)
    Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32)
    St = torch.tensor(sev, dtype=torch.long)
    Mt = torch.tensor(med, dtype=torch.long)

    preds, gts, subjs = [], [], []
    for fold in sorted(fold_dict):
        sp = fold_dict[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        idx = np.where(tr)[0]
        ds = TensorDataset(X[idx], St[idx], Mt[idx], Fn[idx])
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        model = MultiTaskDiffusion(xdim=X.shape[1], n_sev=4).to(DEVICE)  # 条件词表固定 4 类+missing
        if task == "ordinal":
            model.sev_head = torch.nn.Linear(64, 3).to(DEVICE)  # 3 个累积阈值 logits
        elif task == "binary":
            model.sev_head = torch.nn.Linear(64, 1).to(DEVICE)  # 单点 logit
        model.p_uncond = 0.0
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
        alphas = (1 - betas).cumprod(0)
        model.train()
        for ep in range(epochs):
            for xb, sb, mb, fb in dl:
                xb, sb, mb, fb = xb.to(DEVICE), sb.to(DEVICE), mb.to(DEVICE), fb.to(DEVICE)
                B = xb.size(0)
                s_in = torch.where(sb >= 0, sb, torch.full_like(sb, n_cls))  # missing row
                m_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))
                sl, ml, fl, cond = model(xb, s_in, m_in, fb, p_drop=0.1,
                                         active=(True, True, True), cond_mode="teacher")
                # 严重度损失
                valid = sb >= 0
                if loss_type == "ce":
                    l_sev = F.cross_entropy(sl[valid], sb[valid]) if valid.any() else 0.0
                elif loss_type == "bce":
                    target = sb[valid].float()
                    l_sev = F.binary_cross_entropy_with_logits(sl[valid].squeeze(-1), target) if valid.any() else 0.0
                else:  # ordinal: sl 是 [B,3] 累积 logits
                    labels = sb[valid].long()
                    l_sev = 0.0
                    for k in range(3):
                        target = (labels > k).float()
                        l_sev = l_sev + F.binary_cross_entropy_with_logits(sl[valid][:, k], target)
                    l_sev = l_sev / 3
                # 其余任务与 train_p1 一致
                mvalid = mb >= 0
                l_med = F.binary_cross_entropy_with_logits(ml[mvalid].float(), mb[mvalid].float()) if mvalid.any() else 0.0
                l_feat = F.smooth_l1_loss(fl, fb)
                t = torch.randint(0, 1000, (B,), device=DEVICE)
                noise = torch.randn_like(xb)
                at = alphas[t].view(-1, 1)
                xt = at.sqrt() * xb + (1 - at).sqrt() * noise
                eps = model.denoiser(xt, t, cond)
                loss = diff_weight * F.mse_loss(eps, noise) + l_sev + l_med + 0.5 * l_feat
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # 评估：全程 uncond
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for i in te_idx:
                xb = X[i:i+1].unsqueeze(0).to(DEVICE)
                s_dummy = torch.full((1,), n_cls, dtype=torch.long, device=DEVICE)
                m_dummy = torch.full((1,), 2, dtype=torch.long, device=DEVICE)
                sl, ml, fl, _ = model(xb, s_dummy, m_dummy, torch.zeros((1, 15), device=DEVICE),
                                      p_drop=0, cond_mode="uncond")
                if loss_type == "ce":
                    p = int(sl.argmax(-1).item())
                elif loss_type == "bce":
                    p = int((sl.item() > 0))
                else:
                    p = int((torch.sigmoid(sl) > 0.5).sum().item())
                if sev[i] >= 0:
                    preds.append(p); gts.append(int(sev[i])); subjs.append(str(subj[i]))
    y = np.array(gts); p = np.array(preds); s = np.array(subjs)
    m = metrics_sev(y, p)
    # subject 级多数投票
    sy, sp = [], []
    for sub in np.unique(s):
        idx = s == sub
        sy.append(int(np.bincount(y[idx]).argmax()))
        sp.append(int(np.bincount(p[idx]).argmax()))
    ms = metrics_sev(np.array(sy), np.array(sp))
    print(f"RESULT {cohort} {folds} {task} seed{seed} ep{epochs} | "
          f"diffW={diff_weight} window F1={m['f1']:.4f} acc={m['acc']:.4f} k={m['kappa']:.4f} | "
          f"subject F1={ms['f1']:.4f} acc={ms['acc']:.4f} k={ms['kappa']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="BMCLab")
    ap.add_argument("--folds", default="6fold", choices=["6fold", "loso"])
    ap.add_argument("--task", default="multiclass", choices=["multiclass", "ordinal", "binary"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--diff-weight", type=float, default=1.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run(a.cohort, a.folds, a.task, a.seed, a.epochs, a.diff_weight)
