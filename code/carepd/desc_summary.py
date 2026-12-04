# -*- coding: utf-8 -*-
"""汇总 desc_*.npz：13 维统计后换算成 15 维口径（死维度 6/12 贡献 0）。"""
import paths as _paths
import os, glob, json
import numpy as np
from scipy.stats import spearmanr

RES = str(_paths.RES)


def m(y, p, mask):
    mae = float(np.mean(np.abs(y[:, mask] - p[:, mask])))
    rho = float(np.nanmean([spearmanr(y[:, i], p[:, i]).statistic for i in np.where(mask)[0]]))
    return mae, rho


rows = []
for f in sorted(glob.glob(os.path.join(RES, "desc_*.npz"))):
    d = np.load(f)
    y, p, fid, mask = d["true_std"], d["pred_std"], d["fold"], d["valid"].astype(bool)
    name = os.path.basename(f)[5:-len("_seed0.npz")]
    mae13, rho = m(y, p, mask)
    mae15 = mae13 * 13 / 15
    pm, pr = [], []
    for k in np.unique(fid):
        mm = fid == k
        if mm.sum() > 5:
            a, b = m(y[mm], p[mm], mask)
            pm.append(a * 13 / 15); pr.append(b)
    rows.append(dict(key=name, n=len(y), mae15=mae15, rho=rho,
                     mae_fm=float(np.mean(pm)), mae_fs=float(np.std(pm)),
                     rho_fm=float(np.mean(pr)), rho_fs=float(np.std(pr))))

print(f"{'method':22s} {'n':>6s} {'MAE15':>7s} {'RHO':>6s} {'MAE±sd':>14s} {'RHO±sd':>14s}")
for r in rows:
    print(f"{r['key']:22s} {r['n']:6d} {r['mae15']:7.3f} {r['rho']:6.3f} "
          f"{r['mae_fm']:6.3f}±{r['mae_fs']:.3f} {r['rho_fm']:6.3f}±{r['rho_fs']:.3f}")
print("JSON", json.dumps(rows, ensure_ascii=False))
