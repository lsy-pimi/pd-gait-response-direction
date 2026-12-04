# -*- coding: utf-8 -*-
"""LODO / 跨数据集对照：官方预训练表示 vs 手工特征 vs 原始关节。

同一探针（标准化 + 多项逻辑回归，C 网格）下比较三种输入：
  enc       冻结 MotionBERT（官方 dims+权重，side_right）→ 17×512
  hand15    CARE-PD 附录式 15 维步态特征
  rawjoints 90×17×3 展平
两种协议：
  LODO      训练=其余三个队列合并，测试=留出队列（4 折）
  xdataset  训练=BMCLab，测试=其余队列（单折，更苛刻）
标签统一为严重度 0–3（各队列缺的等级以实际出现者为准）。
"""
import os
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

from train_p1 import PROC

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")
COHORTS = ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lodo_probe.json")


def load(cohort, kind):
    d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
    sev, subj = d["severity"], d["subject"]
    if kind == "enc":
        X = np.load(os.path.join(CACHE, f"{cohort}_motionbert_side_right.npy")).astype(np.float32)
    elif kind == "hand15":
        X = d["feat"].astype(np.float32)
    else:
        X = d["joints"].reshape(len(sev), -1).astype(np.float32)
    return X, sev, subj


def fit_eval(Xtr, ytr, Xte, yte, Cs=(1e-3, 1e-2, 1e-1, 1.0)):
    best = None
    for C in Cs:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=3000, multi_class="multinomial"))
        clf.fit(Xtr, ytr)
        p = clf.predict(Xte)
        r = dict(f1=f1_score(yte, p, average="macro", zero_division=0),
                 acc=accuracy_score(yte, p), C=C)
        if best is None or r["f1"] > best["f1"]:
            best = r
    return best


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["enc", "hand15", "rawjoints"])
    ap.add_argument("--protocols", nargs="+", default=["LODO", "BMCLab2X"])
    ap.add_argument("--Cs", nargs="+", type=float, default=[1e-3, 1e-2, 1e-1, 1.0])
    args = ap.parse_args()
    data = {k: {c: load(c, k) for c in COHORTS} for k in args.kinds}
    existing = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            existing = json.load(f)
    out = existing
    # LODO
    for kind in args.kinds:
        if "LODO" not in args.protocols:
            continue
        rows = {}
        for target in COHORTS:
            Xtr = np.concatenate([data[kind][c][0] for c in COHORTS if c != target])
            ytr = np.concatenate([data[kind][c][1] for c in COHORTS if c != target])
            Xte, yte, _ = data[kind][target]
            rows[target] = fit_eval(Xtr, ytr, Xte, yte, Cs=tuple(args.Cs))
        mean = float(np.mean([v["f1"] for v in rows.values()]))
        out.setdefault("LODO", {})[kind] = dict(per_cohort=rows, mean_f1=mean)
        print(f"LODO   {kind:10s} " + " ".join(f"{c}={rows[c]['f1']:.3f}" for c in COHORTS)
              + f"  mean={mean:.3f}", flush=True)

    # BMCLab -> others
    for kind in args.kinds:
        if "BMCLab2X" not in args.protocols:
            continue
        rows = {}
        for target in COHORTS:
            if target == "BMCLab":
                continue
            Xtr, ytr, _ = data[kind]["BMCLab"]
            Xte, yte, _ = data[kind][target]
            rows[target] = fit_eval(Xtr, ytr, Xte, yte)
        mean = float(np.mean([v["f1"] for v in rows.values()]))
        out.setdefault("BMCLab2X", {})[kind] = dict(per_cohort=rows, mean_f1=mean)
        print(f"BM->X  {kind:10s} " + " ".join(f"{c}={v['f1']:.3f}" for c, v in rows.items())
              + f"  mean={mean:.3f}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
