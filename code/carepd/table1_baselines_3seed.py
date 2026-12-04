# -*- coding: utf-8 -*-
"""表 I 统一 3 种子补跑：外部基线 RF / MixSTE / GaitForeMer（BMCLab）。

每个方法 × 协议(6fold/loso) × seed(0/1/2) 训练一次，输出与本文完全一致的
8 个窗级指标（train_p1.metrics_*）：
    sev Acc/F1/kappa, med Acc/F1/kappa, feat MAE/rho
保存到 results/table1_3seed/{method}_{protocol}_seed{seed}.npz

口径与本文主表一致：官方按受试者划分、归一化统计量只用训练折、三任务头联合训练、
50ep、窗级池化。不修改任何既有文件。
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
from train_p1 import (fold_file, PROC, DEVICE, metrics_sev, metrics_med, metrics_feat)

OUT = os.path.join(HERE, "results", "table1_3seed")


def load_bmclab():
    d = np.load(os.path.join(PROC, "BMCLab.npz"))
    return (d["joints"], d["severity"], d["medication"], d["feat"], d["subject"])


def folds_of(protocol):
    with open(fold_file("BMCLab", protocol), "rb") as f:
        return pickle.load(f)


def evaluate_and_save(method, protocol, seed, gt, pred):
    res = {"sev": metrics_sev(gt["sev"], pred["sev"]),
           "med": metrics_med(gt["med"], pred["med"]),
           "feat": metrics_feat(gt["feat"], pred["feat"])}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{method}_{protocol}_seed{seed}.npz")
    np.savez(path, **{f"metric_{t}_{m}": v for t, mv in res.items() for m, v in mv.items()})
    print(f"RESULT {method:11s} {protocol:6s} seed{seed} "
          f"sev {res['sev']['acc']:.3f}/{res['sev']['f1']:.3f}/{res['sev']['kappa']:.3f} "
          f"med {res['med']['acc']:.3f}/{res['med']['f1']:.3f}/{res['med']['kappa']:.3f} "
          f"feat {res['feat']['mae']:.3f}/{res['feat']['rho']:.3f} n={len(gt['sev'])}",
          flush=True)
    return res


# ------------------------------------------------------------------ RandomForest
def run_rf(protocol, seed, epochs=50):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    joints, sev, med, feat, subj = load_bmclab()
    folds = folds_of(protocol)
    flat = int(np.prod(joints.shape[1:]))
    J = joints.reshape(len(joints), -1)
    gt = {"sev": [], "med": [], "feat": []}
    pr = {"sev": [], "med": [], "feat": []}
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm, js = J[tr].mean(0), J[tr].std(0) + 1e-5
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        Jn, Fn = (J - jm) / js, (feat - fm) / fs
        # sev / med 采用 15 维步态特征（经典基线口径，与 baselines_classical 一致）
        k = sev[tr] >= 0
        clf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
        clf.fit(Fn[tr][k], sev[tr][k])
        keep = sev[te] >= 0
        gt["sev"].append(sev[te][keep]); pr["sev"].append(clf.predict(Fn[te][keep]))
        k = med[tr] >= 0
        clf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
        clf.fit(Fn[tr][k], med[tr][k])
        keep = med[te] >= 0
        gt["med"].append(med[te][keep]); pr["med"].append(clf.predict(Fn[te][keep]))
        # 特征回归用关节窗（与 desc_bench.run_rf 一致）
        reg = RandomForestRegressor(n_estimators=200, max_features="sqrt",
                                    random_state=seed, n_jobs=-1)
        reg.fit(Jn[tr], feat[tr])
        gt["feat"].append(Fn[te]); pr["feat"].append((reg.predict(Jn[te]) - fm) / fs)
    gt = {k: np.concatenate(v) for k, v in gt.items()}
    pr = {k: np.concatenate(v) for k, v in pr.items()}
    return evaluate_and_save("rf", protocol, seed, gt, pr)


# ------------------------------------------------------------------ MixSTE
def run_mixste(protocol, seed, epochs=50):
    from mixste_model import MixSTE
    joints, sev, med, feat, subj = load_bmclab()
    folds = folds_of(protocol)
    flat = int(np.prod(joints.shape[1:]))
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    gt = {"sev": [], "med": [], "feat": []}
    pr = {"sev": [], "med": [], "feat": []}
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm, js = joints[tr].reshape(-1, flat).mean(0), joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        X3 = X.reshape(len(joints), 30, 17, 3)
        Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        n_cls = int(sev[sev >= 0].max()) + 1
        model = MixSTE(ratio=64, depth=4, n_cls=n_cls).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), 64):
                b = perm[b0:b0 + 64]
                sl, ml, fl = model(X3[b])
                sb = torch.tensor(sev[b], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[b], dtype=torch.long, device=DEVICE)
                loss = (F.cross_entropy(sl, sb)
                        + F.binary_cross_entropy_with_logits(ml.float(), mb.float())
                        + F.smooth_l1_loss(fl, Fn[b]))
                opt.zero_grad(); loss.backward()
                nn_clip(model); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                b = te_idx[b0:b0 + 128]
                sl, ml, fl = model(X3[b])
                pr["sev"].append(sl.argmax(-1).cpu().numpy())
                pr["med"].append((ml.float() > 0).cpu().numpy())
                pr["feat"].append(fl.cpu().numpy())
                gt["sev"].append(sev[b]); gt["med"].append(med[b])
                gt["feat"].append(Fn[b].cpu().numpy())
    gt = {k: np.concatenate(v) for k, v in gt.items()}
    pr = {k: np.concatenate(v) for k, v in pr.items()}
    return evaluate_and_save("mixste", protocol, seed, gt, pr)


# ------------------------------------------------------------------ GaitForeMer
def run_gaitformer(protocol, seed, epochs=50):
    from baseline_gaitformer import GaitForeMerClf
    joints, sev, med, feat, subj = load_bmclab()
    folds = folds_of(protocol)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    n_cls = int(sev[sev >= 0].max()) + 1
    Xs = torch.tensor(joints, dtype=torch.float32, device=DEVICE)
    med_np = np.asarray(med)
    gt = {"sev": [], "med": [], "feat": []}
    pr = {"sev": [], "med": [], "feat": []}
    gt_fstd, gt_fmean = [], []
    for fold in sorted(folds):
        sp = folds[fold]
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        Fn_t = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
        model = GaitForeMerClf(n_cls).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        idx = np.where(tr & (sev >= 0))[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), 64):
                b = perm[b0:b0 + 64]
                s, m, f = model(Xs[b])
                loss = F.cross_entropy(s, torch.tensor(sev[b], dtype=torch.long, device=DEVICE))
                k = med[b] >= 0
                if k.any():
                    loss = loss + F.binary_cross_entropy_with_logits(
                        m[k], torch.tensor(med[b][k], dtype=torch.float32, device=DEVICE))
                # 与 MixSTE/enc 统一：在训练折标准化尺度上做 smooth-L1
                loss = loss + F.smooth_l1_loss(f, Fn_t[b])
                opt.zero_grad(); loss.backward()
                nn_clip(model); opt.step()
        model.eval()
        sel = np.where(te & (sev >= 0))[0]
        selm = np.where(te & (med_np >= 0))[0]
        with torch.no_grad():
            if len(sel):
                s, _, f = model(Xs[sel])
                pr["sev"].append(s.argmax(-1).cpu().numpy())
                pr["feat"].append(f.cpu().numpy())
                gt["sev"].append(sev[sel]); gt["feat"].append(Fn_t[sel].cpu().numpy())
            if len(selm):
                _, m, _ = model(Xs[selm])
                pr["med"].append((m > 0).cpu().numpy())
                gt["med"].append(med_np[selm])
    gt = {k: np.concatenate(v) for k, v in gt.items()}
    pr = {k: np.concatenate(v) for k, v in pr.items()}
    return evaluate_and_save("gaitformer", protocol, seed, gt, pr)


def nn_clip(model):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)


RUN = {"rf": run_rf, "mixste": run_mixste, "gaitformer": run_gaitformer}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(RUN), required=True)
    ap.add_argument("--protocol", choices=["6fold", "loso"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    print("device", DEVICE, a.method, a.protocol, "seed", a.seed, flush=True)
    RUN[a.method](a.protocol, a.seed, a.epochs)
