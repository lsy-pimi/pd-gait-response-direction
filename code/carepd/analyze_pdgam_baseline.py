# -*- coding: utf-8 -*-
"""PD-GaM 基线行分析：窗级/受试者级指标 + 逐类 F1 + 受试者聚类 bootstrap CI。

用法：python analyze_pdgam_baseline.py [--cohort PD-GaM] [--folds 6fold] [--seeds 0 1 2]
输出：results/pdgam_baseline_summary.json / .txt
"""
import os
import json
import argparse
import numpy as np
from sklearn.metrics import f1_score, cohen_kappa_score

RES = os.path.dirname(os.path.abspath(__file__)) + r"\results"


def prf(y, p, K):
    cm = np.zeros((K, K), int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    out = []
    for k in range(K):
        tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append(dict(cls=k, support=int(cm[k, :].sum()), prec=prec, rec=rec, f1=f))
    return cm, out


def macro(y, p):
    K = int(max(y.max(), p.max())) + 1
    _, cls = prf(y, p, K)
    return float(np.mean([c["f1"] for c in cls]))


def subject_level(subj, y, prob):
    """受试者级：对每个受试者取其窗口概率均值后 argmax。"""
    us = np.unique(subj)
    sy, sp = [], []
    for s in us:
        m = subj == s
        sy.append(int(np.bincount(y[m]).argmax()))
        sp.append(int(prob[m].mean(0).argmax()))
    return np.array(sy), np.array(sp)


def cluster_boot(subj, y, prob, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(subj)
    idx = {s: np.where(subj == s)[0] for s in us}
    vals = []
    for _ in range(B):
        pick = rng.choice(us, size=len(us), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        vals.append(macro(y[ii], prob[ii].argmax(1)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def walk_level(walk, y, prob, subj):
    """行走段级：每段窗口概率取均值后 argmax（与 GAITGen 的 segment 级口径对齐）。"""
    uw = np.unique(walk)
    wy, wp, ws = [], [], []
    for w in uw:
        m = walk == w
        wy.append(int(np.bincount(y[m]).argmax()))
        wp.append(int(prob[m].mean(0).argmax()))
        ws.append(subj[m][0])
    return np.array(wy), np.array(wp), np.array(ws)


def boot_generic(groups, y, pred, B=2000, seed=0):
    """按受试者重采样的聚类 bootstrap（对任意评估单元）。"""
    rng = np.random.default_rng(seed)
    us = np.unique(groups)
    idx = {s: np.where(groups == s)[0] for s in us}
    vals = []
    for _ in range(B):
        pick = rng.choice(us, size=len(us), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        vals.append(macro(y[ii], pred[ii]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="PD-GaM")
    ap.add_argument("--folds", default="6fold")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tag", default="", help="预测文件后缀，如 bal/ord/balord")
    a = ap.parse_args()
    tag = f"_{a.tag}" if a.tag else ""

    rows = []
    for sd in a.seeds:
        p = os.path.join(RES, f"preds_{a.cohort}_{a.folds}_seed{sd}{tag}.npz")
        if not os.path.exists(p):
            print(f"[skip] {p}")
            continue
        z = np.load(p, allow_pickle=True)
        y, P, subj = z["sev_true"], z["sev_prob"], z["subject"]
        pred = P.argmax(1)
        K = P.shape[1]
        cm, cls = prf(y, pred, K)
        sy, sp = subject_level(subj, y, P)
        wy, wp, wsubj = walk_level(z["walk"], y, P, subj)
        _, wcls = prf(wy, wp, K)
        rows.append(dict(
            seed=sd, n=int(len(y)), n_walk=int(len(wy)),
            acc=float((pred == y).mean()),
            f1=float(np.mean([c["f1"] for c in cls])),
            kappa=float(cohen_kappa_score(y, pred)),
            f1_subj=float(macro(sy, sp)),
            f1_walk=float(np.mean([c["f1"] for c in wcls])),
            acc_walk=float((wy == wp).mean()),
            per_class={c["cls"]: dict(support=c["support"], prec=round(c["prec"], 4),
                                      rec=round(c["rec"], 4), f1=round(c["f1"], 4)) for c in cls},
            per_class_walk={c["cls"]: dict(support=c["support"], prec=round(c["prec"], 4),
                                           rec=round(c["rec"], 4), f1=round(c["f1"], 4)) for c in wcls},
            cm=cm.tolist(),
            ci95=cluster_boot(subj, y, P),
            ci95_walk=boot_generic(wsubj, wy, wp),
        ))

    print(f"\n=== {a.cohort} {a.folds} {a.tag or '基线（无合成数据）'} ===")
    print(f"{'seed':>4} {'acc':>6} {'F1_win':>7} {'F1_walk':>8} {'acc_walk':>9} "
          f"{'F1_subj':>8}  CI95(walk)")
    for r in rows:
        print(f"{r['seed']:>4} {r['acc']:6.3f} {r['f1']:7.3f} {r['f1_walk']:8.3f} "
              f"{r['acc_walk']:9.3f} {r['f1_subj']:8.3f}  "
              f"[{r['ci95_walk'][0]:.3f}, {r['ci95_walk'][1]:.3f}]")
    if rows:
        print(f"{'mean':>4} {np.mean([r['acc'] for r in rows]):6.3f} "
              f"{np.mean([r['f1'] for r in rows]):7.3f} "
              f"{np.mean([r['f1_walk'] for r in rows]):8.3f} "
              f"{np.mean([r['acc_walk'] for r in rows]):9.3f} "
              f"{np.mean([r['f1_subj'] for r in rows]):8.3f}")
        print(f"{'sd':>4} {np.std([r['acc'] for r in rows]):6.3f} "
              f"{np.std([r['f1'] for r in rows]):7.3f} "
              f"{np.std([r['f1_walk'] for r in rows]):8.3f} "
              f"{np.std([r['acc_walk'] for r in rows]):9.3f} "
              f"{np.std([r['f1_subj'] for r in rows]):8.3f}")
        print("\n逐类（seed0, walk 级）：")
        for k, v in rows[0]["per_class_walk"].items():
            print(f"  class {k}: support={v['support']:5d} prec={v['prec']:.3f} "
                  f"rec={v['rec']:.3f} f1={v['f1']:.3f}")
        print("\n逐类（seed0, window 级）：")
        for k, v in rows[0]["per_class"].items():
            print(f"  class {k}: support={v['support']:5d} prec={v['prec']:.3f} "
                  f"rec={v['rec']:.3f} f1={v['f1']:.3f}")
        print("\n混淆矩阵（seed0, 行=真/列=预测）：")
        print(np.array(rows[0]["cm"]))

    out = os.path.join(RES, f"pdgam_baseline_summary{tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
