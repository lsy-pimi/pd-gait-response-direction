# -*- coding: utf-8 -*-
"""逐折对照：给定若干 tag 的 preds，按受试者归折，输出每折 walk 级 macro-F1 与 win 级 macro-F1。"""
import os
import sys
import json
import pickle
import numpy as np

import train_p1 as base
from analyze_pdgam_baseline import walk_level, prf, macro

RES = base.RES_DIR


def fold_of_subject(cohort, folds, subj_arr):
    with open(base.fold_file(cohort, folds), "rb") as f:
        F = pickle.load(f)
    m = {}
    for k, v in F.items():
        for s in v["eval"]:
            m[str(s)] = k
    return np.array([m.get(str(s), -1) for s in subj_arr])


def main():
    cohort = "PD-GaM"
    folds = "6fold"
    tags = sys.argv[1:] or ["", "bal"]
    out = {}
    print(f"{'variant':>14} {'fold':>5} {'n_walk':>7} {'F1_walk':>8} {'n_win':>6} "
          f"{'F1_win':>7}  sev_te(c0,c1,c2,c3)")
    for tag in tags:
        p = os.path.join(RES, f"preds_{cohort}_{folds}_seed0{'_' + tag if tag else ''}.npz")
        if not os.path.exists(p):
            print(f"[skip] {p}")
            continue
        z = np.load(p, allow_pickle=True)
        y, P, subj, walk = z["sev_true"], z["sev_prob"], z["subject"], z["walk"]
        pred = P.argmax(1)
        fd = fold_of_subject(cohort, folds, subj)
        rows = []
        for k in sorted(set(fd.tolist())):
            ii = fd == k
            if ii.sum() == 0:
                continue
            wy, wp, _ = walk_level(walk[ii], y[ii], P[ii], subj[ii])
            _, wcls = prf(wy, wp, P.shape[1])
            _, cls = prf(y[ii], pred[ii], P.shape[1])
            f1w = float(np.mean([c["f1"] for c in wcls]))
            f1n = float(np.mean([c["f1"] for c in cls]))
            dist = np.bincount(y[ii], minlength=P.shape[1]).tolist()
            print(f"{(tag or 'baseline'):>14} {k:>5} {len(wy):>7} {f1w:8.3f} "
                  f"{int(ii.sum()):>6} {f1n:7.3f}  {dist}")
            rows.append(dict(fold=int(k), n_walk=int(len(wy)), f1_walk=f1w,
                             n_win=int(ii.sum()), f1_win=f1n, sev_dist=dist))
        out[tag or "baseline"] = rows
        allw = np.concatenate([[r["f1_walk"]] for r in rows])
        print(f"{(tag or 'baseline'):>14} {'ALL':>5} {'':>7} {np.mean(allw):8.3f} "
              f"{sum(r['n_win'] for r in rows):>6} "
              f"{np.mean([r['f1_win'] for r in rows]):7.3f}   <- 逐折均值（非合并）")
        print()
    op = os.path.join(RES, "lift_perfold.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", op)


if __name__ == "__main__":
    main()
