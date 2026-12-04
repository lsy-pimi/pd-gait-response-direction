# -*- coding: utf-8 -*-
"""P6: 治疗响应轴的测量学三件套（借鉴 PD-GaitState npj2026 的可靠性框架）。
1) ICC(1) / SEM / MDC95：同受试者同状态的重复 walk 估计 walk 级测量误差；
2) McNemar：配对 ON/OFF 中连续轴 vs 序数 UPDRS 的改善检出率；
3) 阈值敏感性：检出优势在多大阈值上消失，以及是否超过 MDC95 后趋同。
轴定义与 p5_treatment_axis.py 完全一致（BMCLab train 配对差分，冻结缩放与 w）。
"""
import os
import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5_treatment_axis import derive_axis, score_cohort, FEAT_NAMES, load


def walk_level_scores(cohort, mu, sigma, w):
    """每个 (subject, state, walk) 一个分数 = 该 walk 所有窗口的均值。"""
    d, sc = score_cohort(cohort, mu, sigma, w)
    keys = {}
    for s, m, wk, v in zip(d["subject"], d["medication"], d["walk"], sc):
        if m < 0:
            continue
        keys.setdefault((str(s), int(m), str(wk)), []).append(v)
    out = {}
    for (s, m, wk), vs in keys.items():
        out.setdefault((s, m), []).append(np.mean(vs))
    return out


def icc1(groups):
    """One-way random effects ICC(1,1) + SEM，来自不平衡组的方差分析近似。"""
    allv = np.concatenate(groups)
    k = np.mean([len(g) for g in groups])
    n = len(groups)
    grand = allv.mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (n - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(allv) - n)
    icc = (msb - msw) / (msb + (k - 1) * msw)
    sem = np.sqrt(max(msw, 0))
    return icc, sem, msw, msb, k


def reliability(mu, sigma, w):
    wl = walk_level_scores("BMCLab", mu, sigma, w)
    # 按 state 分组：(subject) -> walks，仅保留 ≥2 walks 的受试者
    for state, name in ((0, "ON"), (1, "OFF")):
        groups = [np.array(v) for (s, m), v in wl.items() if m == state and len(v) >= 2]
        icc, sem, msw, msb, k = icc1(groups)
        mdc95 = 1.96 * np.sqrt(2) * sem
        print(f"[可靠性 {name}] subjects={len(groups)}, 平均 walk 数/人={k:.1f}, "
              f"ICC(1,1)={icc:.3f}, SEM={sem:.3f} z, MDC95(walk)={mdc95:.3f} z, "
              f"MDC95(受试者均值, k={k:.0f})={mdc95/np.sqrt(k):.3f} z")
    return wl


def paired_detection(mu, sigma, w, wl):
    """McNemar：轴增大 vs UPDRS 减小；并做阈值敏感性。"""
    d = load("BMCLab")
    sev, subj, med = d["severity"], d["subject"], d["medication"]
    # 每个受试者每状态的平均轴分与平均 severity
    sub_state = {}
    for (s, m), v in wl.items():
        sub_state.setdefault((s, m), {})["axis"] = np.mean(v)
    for s, m, se in zip(subj, med, sev):
        key = (str(s), int(m))
        if m >= 0 and key in sub_state:
            sub_state[key].setdefault("sev", []).append(int(se))

    pairs = []
    for s in np.unique(subj):
        a = sub_state.get((str(s), 0)); b = sub_state.get((str(s), 1))
        if a and b and "sev" in a and "sev" in b:
            pairs.append((s, a["axis"] - b["axis"],
                          np.mean(a["sev"]) - np.mean(b["sev"])))  # Δaxis>0 改善, Δsev<0 改善
    da = np.array([p[1] for p in pairs]); ds = np.array([p[2] for p in pairs])
    print(f"[配对检出] 可用配对 {len(pairs)} 人")

    for thr in (0.0, 0.25, 0.5, 0.8, 1.0):
        pos_axis = da > thr
        pos_sev = ds < 0
        b_ = int(np.sum(pos_axis & ~pos_sev)); c_ = int(np.sum(~pos_axis & pos_sev))
        if b_ + c_ == 0:
            p = 1.0
        else:
            p = mcnemar([[int(np.sum(pos_axis & pos_sev)), b_],
                         [c_, int(np.sum(~pos_axis & ~pos_sev))]], exact=True).pvalue
        print(f"  阈值 {thr:.2f} z: 轴检出 {pos_axis.mean():.1%}, UPDRS 检出 {pos_sev.mean():.1%}, "
              f"McNemar p={p:.3f} (不一致 {b_}/{c_})")
    srm_axis = da.mean() / (da.std(ddof=1) + 1e-8)
    srm_sev = -ds.mean() / (ds.std(ddof=1) + 1e-8)
    print(f"[SRM] 轴 {srm_axis:.3f} vs UPDRS(反向) {srm_sev:.3f}（同一 {len(pairs)} 对）")
    # 轴变化与 UPDRS 变化的关联
    if len(da) >= 5 and ds.std() > 0:
        r = stats.spearmanr(da, ds)
        print(f"[一致性] Δaxis vs ΔUPDRS Spearman ρ={r.statistic:+.3f}, p={r.pvalue:.3f}")


def main():
    mu, sigma, w, deltas = derive_axis()
    print("\n===== P6 测量学三件套 =====")
    wl = reliability(mu, sigma, w)
    paired_detection(mu, sigma, w, wl)


if __name__ == "__main__":
    main()
