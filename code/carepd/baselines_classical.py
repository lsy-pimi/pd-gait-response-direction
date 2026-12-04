# -*- coding: utf-8 -*-
"""传统机器学习基线：15 维步态特征 + RandomForest / HistGradientBoosting（≈XGBoost 同类）。
划分与口径与 train_p1 完全一致（官方 6-fold / LOSO，按受试者隔离，特征统计仅用训练折）。
任务：严重度（BMCLab/PD-GaM/3DGait）+ 服药（BMCLab）。窗级 + 受试者级。"""
import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import fold_file, PROC, metrics_sev, metrics_med, subject_vote

SEED = 0


def pooled_metrics(y, p, subjects, vote):
    ys, ps = [], []
    for s in np.unique(subjects):
        idx = subjects == s
        ys.append(int(np.bincount(y[idx].astype(int)).argmax()))
        ps.append(int(np.bincount(p[idx].astype(int), minlength=max(int(y.max()) + 1, 2)).argmax()))
    return dict(win=metrics_sev(y, p), subj=metrics_sev(np.array(ys), np.array(ps)) if vote else None)


def run_severity(cohort, protocol, model_name):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    feat, sev, subj = d["feat"], d["severity"], d["subject"]
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    ys, ps, all_subj = [], [], []
    for fold in sorted(folds):
        split = folds[fold]
        tr = np.isin(subj, np.array(split["train"], dtype=str))
        te = np.isin(subj, np.array(split["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        Fn = (feat - fm) / fs
        xtr, ytr = Fn[tr], sev[tr]
        xte = Fn[te]
        k = ytr >= 0
        xtr, ytr = xtr[k], ytr[k]
        if model_name == "rf":
            m = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
        else:
            m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED)
        m.fit(xtr, ytr)
        ys.append(sev[te][sev[te] >= 0])
        ps.append(m.predict(xte)[sev[te] >= 0])
        all_subj.append(subj[te][sev[te] >= 0])
    y = np.concatenate(ys); p = np.concatenate(ps); s = np.concatenate(all_subj)
    r = pooled_metrics(y, p, s, vote=True)
    print(f"{cohort:8s} {protocol:6s} {model_name:5s}  sev win Acc {r['win']['acc']:.3f} F1 {r['win']['f1']:.3f} "
          f"k {r['win']['kappa']:.3f} | subj F1 {r['subj']['f1']:.3f} k {r['subj']['kappa']:.3f}")
    return r


def run_medication(cohort, protocol, model_name):
    d = np.load(os.path.join(PROC, f"{cohort}.npz"))
    feat, med, subj = d["feat"], d["medication"], d["subject"]
    with open(fold_file(cohort, protocol), "rb") as f:
        folds = pickle.load(f)
    ys, ps, all_subj = [], [], []
    for fold in sorted(folds):
        split = folds[fold]
        tr = np.isin(subj, np.array(split["train"], dtype=str))
        te = np.isin(subj, np.array(split["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        fm, fs = feat[tr].mean(0), feat[tr].std(0) + 1e-5
        Fn = (feat - fm) / fs
        k = med[tr] >= 0
        xtr, ytr = Fn[tr][k], med[tr][k]
        if model_name == "rf":
            m = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
        else:
            m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED)
        m.fit(xtr, ytr)
        keep = med[te] >= 0
        ys.append(med[te][keep])
        ps.append(m.predict(Fn[te][keep]))
        all_subj.append(subj[te][keep])
    y = np.concatenate(ys); p = np.concatenate(ps); s = np.concatenate(all_subj)
    win = metrics_med(y, p)
    ys2, ps2 = [], []
    for s_ in np.unique(s):
        idx = s == s_
        ys2.append(int(np.bincount(y[idx].astype(int)).argmax()))
        ps2.append(int(np.bincount(p[idx].astype(int), minlength=2).argmax()))
    subj_m = metrics_med(np.array(ys2), np.array(ps2))
    print(f"{cohort:8s} {protocol:6s} {model_name:5s}  med win Acc {win['acc']:.3f} F1 {win['f1']:.3f} "
          f"k {win['kappa']:.3f} | subj F1 {subj_m['f1']:.3f} k {subj_m['kappa']:.3f}")
    return dict(win=win, subj=subj_m)


def main():
    out = []
    for model in ("rf", "histgb"):
        for cohort in ("BMCLab", "PD-GaM", "3DGait"):
            for proto in ("6fold", "loso"):
                out.append((cohort, proto, model, "sev", run_severity(cohort, proto, model)))
        for proto in ("6fold", "loso"):
            out.append(("BMCLab", proto, model, "med", run_medication("BMCLab", proto, model)))

    print("\n=== 汇总（窗级 F1 / κ） ===")
    print("| Cohort | Protocol | Model | Sev F1 | Sev κ | Med F1 | Med κ |")
    print("|---|---|---|---:|---:|---:|---:|")
    for cohort, proto, model, task, r in out:
        if task == "sev":
            print(f"| {cohort} | {proto} | {model.upper()} | {r['win']['f1']:.3f} | {r['win']['kappa']:.3f} | — | — |")
        else:
            print(f"| {cohort} | {proto} | {model.upper()} | — | — | {r['win']['f1']:.3f} | {r['win']['kappa']:.3f} |")


if __name__ == "__main__":
    main()
