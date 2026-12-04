# -*- coding: utf-8 -*-
"""表 II 跨队列 3 种子补跑：外部基线 + 同架构去扩散，输出窗级严重度 Acc / 服药 Acc。

方法：rf / mixste / gaitformer / diffusegaitnet / enc
队列：BMCLab / PD-GaM / 3DGait（服药仅 BMCLab 有标签，其余队列 med 恒为 -1）
协议：6fold / loso；seed 0/1/2；epochs 50

保存 results/table2_3seed/{method}_{cohort}_{protocol}_seed{seed}.npz
  metric_sev_acc, metric_med_acc(仅BMCLab), n
口径与 Table I / train_p1 完全一致（官方折、训练折归一化、三任务头联合、50ep、窗级池化）。
DiffuseGaitNet 为原论文严格二分类口径（只报 Acc），单独实现。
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
from train_p1 import (fold_file, PROC, DEVICE, metrics_sev, metrics_med)

OUT = os.path.join(HERE, "results", "table2_3seed")


def load(cohort):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    return d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]


def folds_of(cohort, protocol):
    with open(fold_file(cohort, protocol), "rb") as f:
        return pickle.load(f)


def save(method, cohort, protocol, seed, sev_acc, med_acc, n):
    os.makedirs(OUT, exist_ok=True)
    d = {"metric_sev_acc": float(sev_acc), "n": int(n)}
    if med_acc is not None:
        d["metric_med_acc"] = float(med_acc)
    np.savez(os.path.join(OUT, f"{method}_{cohort}_{protocol}_seed{seed}.npz"), **d)
    med_s = f"{med_acc:.3f}" if med_acc is not None else "—"
    print(f"RESULT {method:14s} {cohort:8s} {protocol:6s} seed{seed} "
          f"sevAcc {sev_acc:.3f} medAcc {med_s} n={n}", flush=True)


def train_loop(method, cohort, protocol, seed, epochs=50):
    from mixste_model import MixSTE
    joints, sev, med, feat, subj = load(cohort)
    folds = folds_of(cohort, protocol)
    flat = int(np.prod(joints.shape[1:]))
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)

    gt = {"sev": [], "med": []}
    pr = {"sev": [], "med": []}

    if method == "rf":
        from sklearn.ensemble import RandomForestClassifier
        J = joints.reshape(len(joints), -1)
        for fold in sorted(folds):
            sp = folds[fold]
            tr = np.isin(subj, np.array(sp["train"], dtype=str))
            te = np.isin(subj, np.array(sp["eval"], dtype=str))
            if tr.sum() < 10 or te.sum() < 1:
                continue
            fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
            Fn = (feat - fm) / fs
            k = sev[tr] >= 0
            m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
            m.fit(Fn[tr][k], sev[tr][k])
            keep = sev[te] >= 0
            gt["sev"].append(sev[te][keep]); pr["sev"].append(m.predict(Fn[te][keep]))
            # 服药仅 BMCLab 有标签
            if cohort == "BMCLab":
                k = med[tr] >= 0
                m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
                m.fit(Fn[tr][k], med[tr][k])
                keep = med[te] >= 0
                gt["med"].append(med[te][keep]); pr["med"].append(m.predict(Fn[te][keep]))
    else:
        n_cls = int(sev[sev >= 0].max()) + 1
        Xs = torch.tensor(joints, dtype=torch.float32, device=DEVICE)
        if method == "gaitformer":
            from baseline_gaitformer import GaitForeMerClf
        for fold in sorted(folds):
            sp = folds[fold]
            tr = np.isin(subj, np.array(sp["train"], dtype=str))
            te = np.isin(subj, np.array(sp["eval"], dtype=str))
            if tr.sum() < 10 or te.sum() < 1:
                continue
            jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
            fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
            X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
            Fn = torch.tensor((feat - fm) / fs, dtype=torch.float32, device=DEVICE)
            if method == "mixste":
                model = MixSTE(ratio=64, depth=4, n_cls=n_cls).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
                Xmodel = X.reshape(len(joints), 30, 17, 3)
            elif method == "enc":
                from train_p1 import MultiTaskDiffusion
                model = MultiTaskDiffusion(xdim=X.shape[1]).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                Xmodel = X.reshape(len(joints), 30, 17, 3)
            elif method == "gaitformer":
                model = GaitForeMerClf(n_cls).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                Xmodel = Xs
            idx = np.where(tr)[0]
            model.train()
            for ep in range(epochs):
                perm = np.random.permutation(idx)
                for b0 in range(0, len(perm), 64):
                    b = perm[b0:b0 + 64]
                    sb = torch.tensor(sev[b], dtype=torch.long, device=DEVICE)
                    mb = torch.tensor(med[b], dtype=torch.long, device=DEVICE)
                    if method == "gaitformer":
                        s, m, f = model(Xmodel[b])
                    elif method == "mixste":
                        s, m, f = model(Xmodel[b])
                    else:  # enc
                        z = model.encoder(Xmodel[b])
                        s, m, f = model.sev_head(z), model.med_head(z).squeeze(-1), model.feat_head(z)
                    loss = (F.cross_entropy(s, sb)
                            + F.binary_cross_entropy_with_logits(m.float(), mb.float())
                            + F.smooth_l1_loss(f, Fn[b]))
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval()
            te_idx = np.where(te)[0]
            with torch.no_grad():
                for b0 in range(0, len(te_idx), 128):
                    b = te_idx[b0:b0 + 128]
                    if method == "gaitformer":
                        s, m, _ = model(Xmodel[b])
                    elif method == "mixste":
                        s, m, _ = model(Xmodel[b])
                    else:
                        z = model.encoder(Xmodel[b])
                        s, m = model.sev_head(z), model.med_head(z).squeeze(-1)
                    keep = sev[b] >= 0
                    if keep.any():
                        gt["sev"].append(sev[b][keep]); pr["sev"].append(s.argmax(-1).cpu().numpy()[keep])
                    if cohort == "BMCLab":
                        keepm = med[b] >= 0
                        if keepm.any():
                            gt["med"].append(med[b][keepm]); pr["med"].append((m.float() > 0).cpu().numpy()[keepm])

    gt_s = np.concatenate(gt["sev"]); pr_s = np.concatenate(pr["sev"])
    sev_acc = metrics_sev(gt_s, pr_s)["acc"]
    med_acc = None
    if cohort == "BMCLab":
        med_acc = metrics_med(np.concatenate(gt["med"]), np.concatenate(pr["med"]))["acc"]
    save(method, cohort, protocol, seed, sev_acc, med_acc, len(gt_s))


def run_diffusegaitnet(cohort, protocol, seed, epochs=50):
    """原论文二分类严格口径；复用 baseline_diffusegaitnet.run，仅取 Acc。"""
    import baseline_diffusegaitnet as dg
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    # 直接调用会 print，改为重实现其 evaluate 以拿 Acc：monkey-patch print 解析
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dg.run(cohort, protocol, epochs, 64, seed)
    line = [l for l in buf.getvalue().splitlines() if "DiffuseGaitNet(strict,binary)" in l][-1]
    import re
    acc = float(re.search(r"Acc ([0-9.]+)", line).group(1))
    save("diffusegaitnet", cohort, protocol, seed, acc, None,
         int(re.search(r"n=(\d+)", line).group(1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["rf", "mixste", "gaitformer", "enc", "diffusegaitnet"], required=True)
    ap.add_argument("--cohort", choices=["BMCLab", "PD-GaM", "3DGait"], required=True)
    ap.add_argument("--protocol", choices=["6fold", "loso"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    print("device", DEVICE, a.method, a.cohort, a.protocol, "seed", a.seed, flush=True)
    if a.method == "diffusegaitnet":
        run_diffusegaitnet(a.cohort, a.protocol, a.seed, a.epochs)
    else:
        train_loop(a.method, a.cohort, a.protocol, a.seed, a.epochs)
