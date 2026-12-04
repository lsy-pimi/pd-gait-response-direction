# -*- coding: utf-8 -*-
"""表 III 消融配置统一训练/评估（6fold 50ep，3 种子，窗级池化）。

用法示例：
  train_ablation.py --cfg sevmed --seed 1
  train_ablation.py --cfg d32 --seed 0
  train_ablation.py --cfg win15 --seed 0 --data-suffix win15
输出 results/table3_new/{cfg}_{seed}.npz (metric_sev_f1/med_f1/feat_rho)
"""
import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_p1 import fold_file, PROC, DEVICE, metrics_sev, metrics_med, metrics_feat
from ablation_model import AblationModel

RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "table3_new")

# 配置 -> (model_kwargs, loss_weights, cond_active, no_cond, data_suffix, epochs)
CONFIGS = {
    "sevmed":     (dict(),                         dict(w_sev=1, w_med=1, w_feat=0), (1,1,0), False, "", 50),
    "nocond":     (dict(),                         dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), True, "", 50),
    "cond_sevfeat":(dict(),                        dict(w_sev=1, w_med=1, w_feat=0.5), (1,0,1), False, "", 50),
    "cond_medfeat":(dict(),                        dict(w_sev=1, w_med=1, w_feat=0.5), (0,1,1), False, "", 50),
    "onehot":     (dict(sev_onehot=True),          dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "heads1":     (dict(layers=1, heads=2),        dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "d32":        (dict(d=32),                     dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "d128":       (dict(d=128),                    dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "layers1":    (dict(layers=1),                 dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "layers4":    (dict(layers=4),                 dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "tcn":        (dict(backbone="tcn"),           dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "diff500":    (dict(diff_steps=500),           dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "diff2000":   (dict(diff_steps=2000),          dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "win15":      (dict(T=15),                     dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "_win15", 50),
    "win45":      (dict(T=45),                     dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "_win45", 50),
    "win60":      (dict(T=60),                     dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "_win60", 50),
    "stride30":   (dict(),                         dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "_stride30", 50),
    "unknowmed":  (dict(),                         dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
    "reg":        (dict(),                         dict(w_sev=1, w_med=1, w_feat=0.5), (1,1,1), False, "", 50),
}


def run(cfg, cohort, protocol, seed, epochs=50, wd=1e-4):
    mkw, lw, cond_active, no_cond, suffix, _ = CONFIGS[cfg]
    data_path = os.path.join(PROC, f"{cohort}{suffix}.npz")
    d = np.load(data_path)
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    T = mkw.get("T", 30)
    flat = int(np.prod(joints.shape[1:]))
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    cond_active = tuple(bool(x) for x in cond_active)

    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)

    gt = {"sev": [], "med": [], "feat": []}
    pr = {"sev": [], "med": [], "feat": []}
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0)
        js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        model = AblationModel(xdim=X.shape[1], T=T, **{k: v for k, v in mkw.items() if k != "T"}).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
        # 修复（2026-12-02）：原为 np.where(sev >= 0)[0]，把测试折窗口也送进了训练。
        # 与 train_p1.py 修复后一致，只训练训练折；缺标签由各任务 loss 的 mask 处理。
        idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), 64):
                b = perm[b0:b0 + 64]
                sb = torch.tensor(sev[b], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[b], dtype=torch.long, device=DEVICE)
                mb_in = torch.where(mb >= 0, mb, torch.full_like(mb, 2))  # -1 -> med missing token
                sl, ml, fl, cond = model(X[b], sb, mb_in, Fn[b], cond_active=cond_active, no_cond=no_cond)
                t = torch.randint(0, model.diff_steps, (len(b),), device=DEVICE)
                noise = torch.randn_like(X[b])
                at = model.alphas[t].view(-1, 1)
                xt = at.sqrt() * X[b] + (1 - at).sqrt() * noise
                eps = model.denoiser(xt, t, cond)
                loss = F.mse_loss(eps, noise)
                k_sev = sb >= 0
                if lw["w_sev"] and k_sev.any():
                    loss = loss + lw["w_sev"] * F.cross_entropy(sl[k_sev], sb[k_sev])
                k = med[b] >= 0
                if lw["w_med"] and k.any():
                    loss = loss + lw["w_med"] * F.binary_cross_entropy_with_logits(
                        ml[k].float(), torch.tensor(med[b][k], dtype=torch.float32, device=DEVICE))
                if lw["w_feat"]:
                    loss = loss + lw["w_feat"] * F.smooth_l1_loss(fl, Fn[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                b = te_idx[b0:b0 + 128]
                sl, ml, fl, _ = model(X[b], None, None, Fn[b], eval_mode=True,
                                      cond_active=cond_active, no_cond=no_cond)
                keep = sev[b] >= 0
                if keep.any():
                    gt["sev"].append(sev[b][keep]); pr["sev"].append(sl.argmax(-1).cpu().numpy()[keep])
                keepm = med[b] >= 0
                if keepm.any():
                    gt["med"].append(med[b][keepm]); pr["med"].append((ml.float() > 0).cpu().numpy()[keepm])
                gt["feat"].append(Fn[b].cpu().numpy()); pr["feat"].append(fl.cpu().numpy())
    r = {"sev_f1": metrics_sev(np.concatenate(gt["sev"]), np.concatenate(pr["sev"]))["f1"],
         "feat_rho": metrics_feat(np.concatenate(gt["feat"]), np.concatenate(pr["feat"]))["rho"]}
    if gt["med"]:
        r["med_f1"] = metrics_med(np.concatenate(gt["med"]), np.concatenate(pr["med"]))["f1"]
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"{cfg}_{cohort}_{protocol}_seed{seed}.npz"), **r)
    print(f"RESULT {cfg:12s} {cohort:8s} {protocol:6s} seed{seed} sevF1 {r['sev_f1']:.3f} "
          f"medF1 {r.get('med_f1', float('nan')):.3f} rho {r['feat_rho']:.3f} n={len(np.concatenate(gt['sev']))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices=list(CONFIGS), required=True)
    ap.add_argument("--cohort", default="BMCLab")
    ap.add_argument("--protocol", default="6fold")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    print("device", DEVICE, a.cfg, a.seed, flush=True)
    run(a.cfg, a.cohort, a.protocol, a.seed, a.epochs, a.wd)
