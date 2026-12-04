# -*- coding: utf-8 -*-
"""逐描述量的响应性：与合成方向同一批 19 对配对受试者、同一口径（段均值 -> 受试者-状态均值 -> ON-OFF）。
输出 results/descriptor_responsiveness.json，供补充材料表 S2 增列使用。"""
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

import p5_treatment_axis as P5  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    mu, sigma, w, _ = P5.derive_axis()
    d, sc = P5.score_cohort("BMCLab", mu, sigma, w)
    feat, med, subj, walk = d["feat"], d["medication"], d["subject"], d["walk"]
    names = list(P5.FEAT_NAMES) + ["direction(合成方向)"]
    cols = [feat[:, j] for j in range(feat.shape[1])] + [sc]
    M = np.stack(cols, axis=1)                     # (n_windows, 16)

    # 段均值（walk 聚合）
    seg = {}
    for s in np.unique(subj):
        for st in (0, 1):
            idx = np.where((subj == s) & (med == st))[0]
            if not len(idx):
                continue
            wl = walk[idx]
            seg[(s, st)] = np.stack([M[idx][wl == q].mean(axis=0) for q in np.unique(wl)])

    rows = []
    for j, name in enumerate(names):
        on_s, off_s, aucs = [], [], []
        for s in np.unique(subj):
            if (s, 0) not in seg or (s, 1) not in seg:
                continue
            on_s.append(seg[(s, 0)][:, j].mean())
            off_s.append(seg[(s, 1)][:, j].mean())
            # 受试者内窗级 AUC（与 metrology_recompute 同口径）
            i = np.where(subj == s)[0]
            on, off = i[med[i] == 0], i[med[i] == 1]
            y = np.r_[np.ones(len(on)), np.zeros(len(off))]
            aucs.append(roc_auc_score(y, np.r_[M[on, j], M[off, j]]))
        dz = np.array(on_s) - np.array(off_s)
        srm = dz.mean() / (dz.std(ddof=1) + 1e-12)
        sign = 1 if dz.mean() >= 0 else -1
        det = float((sign * dz > 0).mean())
        auc = np.array(aucs)
        auc_aligned = auc if sign > 0 else 1 - auc
        rows.append(dict(name=name, srm=round(float(srm), 3), abs_srm=round(abs(float(srm)), 3),
                         direction="ON高" if sign > 0 else "ON低",
                         detect_rate=round(det, 3), n=len(dz),
                         auc_mean=round(float(auc_aligned.mean()), 3),
                         auc_sd=round(float(auc_aligned.std(ddof=1)), 3)))
    rows.sort(key=lambda r: -r["abs_srm"])
    print(f"{'描述量':22s} {'SRM':>7s} {'方向':>5s} {'检出率':>7s} {'受试者内AUC':>12s}")
    for r in rows:
        print(f"{r['name']:22s} {r['srm']:+7.3f} {r['direction']:>5s} {r['detect_rate']:7.1%} "
              f"{r['auc_mean']:.3f}±{r['auc_sd']:.3f}")
    out = dict(note="19 对 BMCLab 配对受试者；段均值->受试者-状态均值；SRM 为 ON-OFF 差的均值/SD；"
                    "检出率按各描述量 ON-OFF 差的总体符号方向计；AUC 已按该符号对齐（ON 为正类）",
               n_pairs=rows[0]["n"], rows=rows)
    p = os.path.join(HERE, "results", "descriptor_responsiveness.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
