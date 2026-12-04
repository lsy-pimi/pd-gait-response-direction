# -*- coding: utf-8 -*-
"""测量学指标重算：ICC / SEM / MDC95 / 段间一致性 / Bland-Altman / SRM 对照。

全部基于 BMCLab 真实特征与真实配对（不依赖任何模型预测），因此不受训练泄漏影响。

口径（与 p5_treatment_axis.py 完全一致，便于与旧数字对齐）：
  - 特征按 BMCLab 训练受试者 z-score（mu/sigma 只取训练折）
  - 每名配对受试者 Δ = mean(ON) − mean(OFF)，轴 w = 平均 Δ 单位化
  - 分数 s = z(feat) · w，窗级；受试者级取该受试者该状态所有段的均值

用法：python metrology_recompute.py
输出：results/metrology.json
"""
import os
import sys
import json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p5_treatment_axis as P5  # noqa: E402

FEAT_NAMES = None


def icc_1_1(groups):
    """单向随机效应、单次测量 ICC(1,1)，支持组内样本量不等（Shrout & Fleiss）。"""
    N = sum(len(g) for g in groups)
    n = len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb = ssb / (n - 1)
    msw = ssw / (N - n)
    n0 = (1.0 / (n - 1)) * (N - sum(len(g) ** 2 for g in groups) / N)
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else np.nan
    return dict(icc=float(icc), msb=float(msb), msw=float(msw), n0=float(n0), n=n, N=N)


def icc_2_1(M):
    """双向随机、绝对一致、单次测量 ICC(2,1)。M: [n_subject, k_walk] 平衡矩阵。"""
    n, k = M.shape
    grand = M.mean()
    row, col = M.mean(1), M.mean(0)
    ssb = k * ((row - grand) ** 2).sum()
    ssr = n * ((col - grand) ** 2).sum()
    sst = ((M - grand) ** 2).sum()
    sse = sst - ssb - ssr
    msb, msr, mse = ssb / (n - 1), ssr / (k - 1), sse / ((n - 1) * (k - 1))
    den = msb + (k - 1) * mse + k * (msr - mse) / n
    return dict(icc=float((msb - mse) / den) if den > 0 else np.nan,
                msb=float(msb), msr=float(msr), mse=float(mse), n=n, k=k)


def balanced_icc2(scores, subj, med, state, reps=200, seed=0):
    """在平衡子集上估 ICC(2,1)：每名受试者在该状态抽 k 段，k = 全体最小段数。"""
    rng = np.random.default_rng(seed)
    subs = []
    for s in np.unique(subj):
        idx = np.where((subj == s) & (med == state))[0]
        if len(idx) >= 2:
            subs.append(idx)
    if len(subs) < 3:
        return None
    k = min(len(i) for i in subs)
    vals = []
    for _ in range(reps):
        M = np.stack([scores[rng.choice(i, k, replace=False)] for i in subs])
        vals.append(icc_2_1(M)["icc"])
    vals = np.array(vals)
    return dict(k=int(k), n_subjects=len(subs), icc_median=float(np.nanmedian(vals)),
                lo=float(np.nanpercentile(vals, 2.5)), hi=float(np.nanpercentile(vals, 97.5)))


def bland_altman(a, b):
    d = a - b
    return dict(bias=float(d.mean()), sd=float(d.std(ddof=1)),
                loa_lo=float(d.mean() - 1.96 * d.std(ddof=1)),
                loa_hi=float(d.mean() + 1.96 * d.std(ddof=1)), n=int(len(d)))


def main():
    mu, sigma, w, deltas = P5.derive_axis()
    d, sc = P5.score_cohort("BMCLab", mu, sigma, w)
    subj, med, sev = d["subject"], d["medication"], d["severity"]

    print("\n" + "=" * 64)
    print("0) 先按 walk 聚合（测量学单位是行走段，不是重叠窗口）")
    seg = {}   # (subject, state) -> 该人该状态各段的平均分数
    for s in np.unique(subj):
        for st in (0, 1):
            idx = np.where((subj == s) & (med == st))[0]
            if not len(idx):
                continue
            wl = d["walk"][idx]
            vals = [sc[idx][wl == w].mean() for w in np.unique(wl)]
            seg[(s, st)] = np.array(vals)
    n_seg = {st: sum(len(v) for (s, st2), v in seg.items() if st2 == st) for st in (0, 1)}
    print(f"  ON: {n_seg[0]} 段；OFF: {n_seg[1]} 段（对比：窗级 {int((med == 0).sum())} / {int((med == 1).sum())}）")

    print("\n1) 段间一致性（同一受试者、同一服药状态内的多段行走）")
    blocks = {}
    for st, name in ((0, "ON"), (1, "OFF")):
        groups = [v for (s, st2), v in seg.items() if st2 == st and len(v) >= 2]
        if not groups:
            continue
        r = icc_1_1(groups)
        k_bar = float(np.mean([len(g) for g in groups]))
        sem = float(np.sqrt(max(r["msw"], 0.0)))          # 与 p6_metrology.py 同口径
        mdc_walk = 1.96 * np.sqrt(2) * sem
        mdc_subj = mdc_walk / np.sqrt(k_bar)
        # 交叉验证：SD×sqrt(1−ICC) 应接近 sqrt(MSW)
        means = np.array([g.mean() for g in groups])
        sem_alt = float(means.std(ddof=1) * np.sqrt(max(1 - r["icc"], 0.0)))
        blocks[name] = dict(icc11=r["icc"], n_subj=r["n"], n_seg=r["N"], k_bar=k_bar,
                            sem=sem, sem_alt=sem_alt, mdc95_walk=float(mdc_walk),
                            mdc95_subject=float(mdc_subj))
        print(f"  {name:3s}: ICC(1,1)={r['icc']:.3f}  {r['n']} 人 / {r['N']} 段（{k_bar:.1f} 段/人）")
        print(f"       SEM={sem:.3f}（交叉验证 {sem_alt:.3f}）  "
              f"MDC95(walk)={mdc_walk:.3f}  MDC95(受试者均值)={mdc_subj:.3f}")

    print("\n2) 平衡子集上的 ICC(2,1)（每受试者抽样等量段，200 次重抽）")
    for st, name in ((0, "ON"), (1, "OFF")):
        subs = [v for (s, st2), v in seg.items() if st2 == st and len(v) >= 2]
        if len(subs) < 3:
            continue
        k = min(len(v) for v in subs)
        rng2 = np.random.default_rng(0)
        vals = [icc_2_1(np.stack([rng2.choice(v, k, replace=False) for v in subs]))["icc"]
                for _ in range(200)]
        vals = np.array(vals)
        r2 = dict(k=int(k), n_subjects=len(subs), icc_median=float(np.nanmedian(vals)),
                  lo=float(np.nanpercentile(vals, 2.5)), hi=float(np.nanpercentile(vals, 97.5)))
        blocks[name]["icc21"] = r2
        print(f"  {name:3s}: ICC(2,1)={r2['icc_median']:.3f} "
              f"[{r2['lo']:.3f}, {r2['hi']:.3f}]  k={r2['k']} 段/人  n={r2['n_subjects']} 人")

    print("\n3) Bland-Altman")
    rng = np.random.default_rng(0)
    # (a) 同状态内两段之差：反映段级测量误差，应与 MDC95(walk) 对照
    within = []
    for (s, st), v in seg.items():
        if len(v) >= 2:
            a, b = rng.choice(len(v), 2, replace=False)
            within.append(v[a] - v[b])
    ba_within = bland_altman(np.array(within), np.zeros(len(within)))
    print(f"  同状态两段差: bias={ba_within['bias']:+.3f} SD={ba_within['sd']:.3f} "
          f"LoA=[{ba_within['loa_lo']:+.3f}, {ba_within['loa_hi']:+.3f}] n={ba_within['n']}")

    # (b) ON − OFF：反映响应幅度
    on_s, off_s, up_off, up_on = [], [], [], []
    for s in np.unique(subj):
        if (s, 0) not in seg or (s, 1) not in seg:
            continue
        on_s.append(seg[(s, 0)].mean()); off_s.append(seg[(s, 1)].mean())
        i = np.where(subj == s)[0]
        ry, med_i = sev[i], med[i]
        uy_on, uy_off = ry[med_i == 0], ry[med_i == 1]
        if len(uy_on) and len(uy_off):
            up_on.append(stats.mode(uy_on, keepdims=False).mode)
            up_off.append(stats.mode(uy_off, keepdims=False).mode)
    on_s, off_s = np.array(on_s), np.array(off_s)
    ba_between = bland_altman(on_s, off_s)
    print(f"  ON−OFF 分数差: bias={ba_between['bias']:+.3f} SD={ba_between['sd']:.3f} "
          f"LoA=[{ba_between['loa_lo']:+.3f}, {ba_between['loa_hi']:+.3f}] n={ba_between['n']}")

    print("\n4) 响应性：方向分数 vs UPDRS-gait（同一批配对受试者）")
    dz = on_s - off_s
    srm_dir = dz.mean() / (dz.std(ddof=1) + 1e-12)
    t_dir, p_dir = stats.ttest_1samp(dz, 0)
    det_dir = float((dz > 0).mean())
    up_on, up_off = np.array(up_on), np.array(up_off)
    du = up_on - up_off  # ON − OFF，负值表示改善（评分降低）
    srm_up = du.mean() / (du.std(ddof=1) + 1e-12)
    t_up, p_up = stats.ttest_1samp(du, 0)
    det_up = float((du < 0).mean())  # UPDRS 改善 = 变负
    print(f"  方向分数 : Δz={dz.mean():+.3f}±{dz.std(ddof=1):.3f}  SRM={srm_dir:.3f}  "
          f"检出改善 {det_dir:.1%}  t={t_dir:.2f}, p={p_dir:.2e}")
    print(f"  UPDRS    : Δ={du.mean():+.3f}±{du.std(ddof=1):.3f}  SRM={srm_up:.3f}  "
          f"检出改善 {det_up:.1%}  t={t_up:.2f}, p={p_up:.2e}")
    print(f"  SRM 比值 : {abs(srm_dir / srm_up):.2f}×")
    print(f"  ΔUPDRS=0 的受试者: {(du == 0).sum()}/{len(du)} = {(du == 0).mean():.1%}")

    # 受试者内 AUC（方向）
    aucs = []
    for s in np.unique(subj):
        i = np.where(subj == s)[0]
        on, off = i[med[i] == 0], i[med[i] == 1]
        if not len(on) or not len(off):
            continue
        y = np.r_[np.ones(len(on)), np.zeros(len(off))]
        aucs.append(roc_auc_score(y, np.r_[sc[on], sc[off]]))
    aucs = np.array(aucs)
    print(f"  受试者内 AUC: {aucs.mean():.3f}±{aucs.std(ddof=1):.3f}（{len(aucs)} 人）")

    out = {
        "axis": {"w": w.round(4).tolist(), "n_pairs_train": len(deltas)},
        "within_state": blocks,
        "bland_altman": {"within_state": ba_within, "on_minus_off": ba_between},
        "responsiveness": {
            "direction": {"delta_mean": float(dz.mean()), "delta_sd": float(dz.std(ddof=1)),
                          "srm": float(srm_dir), "detect_rate": det_dir, "p": float(p_dir), "n": int(len(dz))},
            "updrs": {"delta_mean": float(du.mean()), "delta_sd": float(du.std(ddof=1)),
                      "srm": float(srm_up), "detect_rate": det_up, "p": float(p_up), "n": int(len(du)),
                      "n_unchanged": int((du == 0).sum())},
            "srm_ratio": float(abs(srm_dir / srm_up)),
            "auc_within_subject": {"mean": float(aucs.mean()), "sd": float(aucs.std(ddof=1)), "n": int(len(aucs))},
        },
        "note": "全部基于真实 feat/medication/UPDRS；mu/sigma 只取 BMCLab 训练受试者；与 p5_treatment_axis 同口径",
    }
    p = os.path.join(P5.RES_DIR if hasattr(P5, "RES_DIR") else os.path.join(HERE, "results"), "metrology.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
