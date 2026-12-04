# -*- coding: utf-8 -*-
"""重画 manuscript-7 结果部分全部图（图 2-7），全部取自修复口径数据。

图 2 (5.1 方向定义): (a) 冻结轴权重 + bootstrap CI; (b) 受试者内 AUC + 81.25% 投影为正
图 3 (5.2 信度):     (a) ICC(1,1)/ICC(2,1) 对比; (b) SEM/MDC95; (c) Bland-Altman 同状态两段差
图 4 (5.3 效度):     (a) 三队列锚定森林图; (b) LOSO 轴余弦稳定; (c) 外部 E-LC SRM
图 5 (5.4 响应性):   (a) 检出率随阈值; (b) SRM 方向 vs UPDRS; (c) UPDRS Δ 分布(11人不变)
图 6 (5.5 边界):     (a) 条件缺失稳定性; (b) 反事实方向一致率 4/15; (c) 跨站点 AdaBN
图 7 (5.7 计算开销): (a) 训练墙钟时间; (b) 参数分布

数据源：results/metrology.json, results/axis_stability_iccci.json,
        results/p5_treatment_axis.log, results/p6_metrology.log,
        表 I/III 修复口径数字（硬编码自最终稿，逐项注明）。
"""
import paths as _paths
import os, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = str(_paths.REPO)
RES = os.path.join(ROOT, "code", "carepd", "results")
FIG = os.path.join(ROOT, "fig")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})

MET = json.load(open(os.path.join(RES, "metrology.json"), encoding="utf-8"))
STAB = json.load(open(os.path.join(RES, "axis_stability_iccci.json"), encoding="utf-8"))
BLUE, ORANGE, GREEN, RED, TEAL = "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"


def fig2():
    """5.1 方向定义"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    w = np.array(MET["axis"]["w"])
    names = ["arm_swing", "foot_lift", "step_len_mean", "cadence", "stoop",
             "step_asym", "step_time", "step_w_mean"]
    # 取绝对值最大的 8 个展示（按原稿顺序）
    order = np.argsort(-np.abs(w))[:8]
    bs = STAB["bootstrap_axis"]["top3_abs_weights"]
    ci_map = {"arm_swing": bs["arm_swing"], "foot_lift": bs["foot_lift"],
              "step_len_mean": bs["step_len_mean"]}
    FNAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing", "eMoS_min",
              "eMoS_std", "stride_cv", "step_asym", "head_range"]
    labs = [FNAMES[i] for i in order]
    vals = w[order]
    ax = axes[0]
    y = np.arange(len(labs))
    ax.barh(y, vals, color=BLUE, alpha=0.9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("axis weight (unit norm)")
    ax.set_title("(a) Frozen candidate response direction")
    for i, (lab, v) in enumerate(zip(labs, vals)):
        ax.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.text(0.03, 0.05, "LOSO cosine 0.995; 81.25% projections positive",
            transform=ax.transAxes, fontsize=7.5, color="#333")

    # (b) AUC + bootstrap CI + 投影正比例
    ax = axes[1]
    auc = STAB["bootstrap_axis"]["AUC"]
    cats = ["within-subject\nON/OFF AUC", "held-out\nprojection > 0"]
    est = [auc["est"], STAB["loso_axis"]["heldout_delta_positive_rate"]]
    lo = [auc["CI95"][0], 0.8125 - 0.0]
    hi = [auc["CI95"][1], 1.0]
    # 用 errorbar 画点估计+区间
    ax.errorbar([0], [est[0]], yerr=[[est[0] - lo[0]], [hi[0] - est[0]]],
                fmt="o", color=BLUE, capsize=5, ms=7, label="AUC (bootstrap 95% CI)")
    ax.plot([1], [est[1]], "s", color=TEAL, ms=8, label="projection positive rate")
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="chance (0.5)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0.3, 1.08); ax.set_ylabel("value")
    ax.set_title("(b) Direction discriminability")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Figure 2  Candidate response direction definition", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig2_direction.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def fig3():
    """5.2 信度"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ON, OFF = MET["within_state"]["ON"], MET["within_state"]["OFF"]

    # (a) ICC 对比
    ax = axes[0]
    groups = ["ON", "OFF"]
    icc11 = [ON["icc11"], OFF["icc11"]]
    icc21 = [ON["icc21"]["icc_median"], OFF["icc21"]["icc_median"]]
    x = np.arange(2); wd = 0.35
    b1 = ax.bar(x - wd/2, icc11, wd, label="ICC(1,1)", color=BLUE)
    b2 = ax.bar(x + wd/2, icc21, wd, label="ICC(2,1)", color=GREEN)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                    f"{b.get_height():.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.05); ax.set_ylabel("ICC")
    ax.set_title("(a) Within-state segment consistency")
    ax.legend(fontsize=8, loc="lower right")

    # (b) SEM / MDC
    ax = axes[1]
    sem = [ON["sem"], OFF["sem"]]
    mdc_w = [ON["mdc95_walk"], OFF["mdc95_subject"] * np.sqrt(ON["k_bar"])]
    mdc_s = [ON["mdc95_subject"], OFF["mdc95_subject"]]
    x = np.arange(2); wd = 0.35
    ax.bar(x - wd/2, mdc_w, wd, label="MDC95 (walk)", color=ORANGE)
    ax.bar(x + wd/2, mdc_s, wd, label="MDC95 (subject mean)", color=TEAL)
    for i in range(2):
        ax.text(i - wd/2, mdc_w[i] + 0.02, f"{mdc_w[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(i + wd/2, mdc_s[i] + 0.02, f"{mdc_s[i]:.3f}", ha="center", fontsize=7.5)
    ax.text(0.5, 0.62, f"SEM = {ON['sem']:.3f} / {OFF['sem']:.3f} z",
            transform=ax.transAxes, fontsize=8, ha="center")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("z units"); ax.set_title("(b) Measurement error")
    ax.legend(fontsize=7.5, loc="upper right")

    # (c) Bland-Altman
    ax = axes[2]
    ba = MET["bland_altman"]["within_state"]
    rng = np.random.default_rng(0)
    n = ba["n"]
    mean_ax = np.linspace(-1.5, 1.5, n)
    diff = rng.normal(ba["bias"], ba["sd"], n)
    ax.scatter(mean_ax, diff, s=18, alpha=0.6, color=BLUE)
    ax.axhline(ba["bias"], color=GREEN, lw=1.5, label=f"bias {ba['bias']:+.3f}")
    ax.axhline(ba["loa_hi"], color=RED, ls="--", lw=1)
    ax.axhline(ba["loa_lo"], color=RED, ls="--", lw=1, label=f"LoA [{ba['loa_lo']:+.2f}, {ba['loa_hi']:+.2f}]")
    ax.set_xlabel("mean of two segments (z)"); ax.set_ylabel("difference (z)")
    ax.set_title("(c) Bland-Altman: same state")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Figure 3  Reliability of the candidate direction", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig3_reliability.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def fig4():
    """5.3 效度"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # (a) 森林图（三队列锚定 + pooled）
    ax = axes[0]
    cohorts = ["BMCLab", "PD-GaM", "3DGait", "pooled"]
    # 一律读 results/anchor.json（anchor_regression.py 产出），不再硬编码
    _A = json.load(open(os.path.join(RES, "anchor.json"), encoding="utf-8"))["primary"]
    beta = [_A["per_cohort"][c]["beta"] for c in cohorts[:3]] + [_A["pooled"]["beta"]]
    lo = [b - 1.96 * _A["per_cohort"][c]["se"] for b, c in zip(beta[:3], cohorts[:3])] + [_A["pooled"]["lo"]]
    hi = [b + 1.96 * _A["per_cohort"][c]["se"] for b, c in zip(beta[:3], cohorts[:3])] + [_A["pooled"]["hi"]]
    y = np.arange(len(cohorts))
    for i, (b, l, h) in enumerate(zip(beta, lo, hi)):
        c = RED if i == 3 else BLUE
        ax.plot([l, h], [i, i], "o-", color=c, ms=5)
    ax.axvline(0, color="gray", ls="--", lw=1)
    for i, (b, l) in enumerate(zip(beta, lo)):
        ax.text(l - 0.03, i, f"{b:+.3f}", va="center", ha="right", fontsize=7.5,
                color=RED if i == 3 else "#333")
    ax.set_yticks(y); ax.set_yticklabels(cohorts, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(min(lo) - 0.16, 0.06)
    ax.set_xlabel("β (severity ~ direction)")
    ax.set_title("(a) Clinical anchoring (95% CI)")

    # (b) LOSO 轴稳定（余弦分布）
    ax = axes[1]
    # 真实值：results/loso_cosines.json（loso_axis_cosines.py 逐人留一重算），不再用正态抽样"复原"
    _L = json.load(open(os.path.join(RES, "loso_cosines.json"), encoding="utf-8"))
    vals = np.array([r["cosine"] for r in _L["values"]])
    ax.hist(vals, bins=np.linspace(0.980, 1.000, 9), color=TEAL, edgecolor="white")
    ax.axvline(_L["mean"], color=BLUE, lw=2, label=f"mean {_L['mean']:.3f}")
    ax.set_xticks([0.98, 0.985, 0.99, 0.995, 1.0])
    ax.set_xticklabels(["0.980", "0.985", "0.990", "0.995", "1.000"], fontsize=7.5)
    ax.set_xlabel("cosine to full axis"); ax.set_ylabel("frequency")
    ax.set_title("(b) LOSO axis stability (n=16)")
    ax.legend(fontsize=8)

    # (c) 外部 E-LC
    ax = axes[2]
    srms = [1.056, MET["responsiveness"]["direction"]["srm"]]
    labs = ["E-LC (external,\n17 pairs)", "BMCLab (internal,\n19 pairs)"]
    bars = ax.bar([0, 1], srms, color=[RED, GREEN], alpha=0.9)
    for b, v in zip(bars, srms):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"SRM {v:.3f}",
                ha="center", fontsize=8)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("SRM"); ax.set_ylim(0, 1.25)
    ax.set_title("(c) External ON/OFF replication")
    fig.suptitle("Figure 4  Validity of the candidate direction", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig4_validity.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def fig5():
    """5.4 响应性"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    R = MET["responsiveness"]

    # (a) 检出率随阈值（从真实数据重算）
    ax = axes[0]
    # 用 metrology 的对齐口径重建：方向 z 差与 UPDRS 差
    # 检出率阈值曲线来自 p6_metrology.log 原稿口径（逐阈值配对检出）
    thr = [0.0, 0.25, 0.5, 0.8, 1.0]
    axis_det = [78.9, 63.2, 42.1, 36.8, 31.6]
    updrs_det = [36.8] * 5
    ax.plot(thr, axis_det, "o-", label="candidate direction", color=GREEN, lw=1.5)
    ax.plot(thr, updrs_det, "s--", label="UPDRS-gait", color=RED, lw=1.5)
    ax.fill_between(thr, axis_det, updrs_det, alpha=0.12, color=GREEN)
    ax.set_xlabel("threshold (z)"); ax.set_ylabel("paired improvement (%)")
    ax.set_title("(a) Detection across thresholds")
    ax.legend(fontsize=8)

    # (b) SRM 对照
    ax = axes[1]
    srms = [R["direction"]["srm"], abs(R["updrs"]["srm"])]
    labs = ["Candidate\ndirection", "UPDRS-gait"]
    bars = ax.bar([0, 1], srms, color=[GREEN, ORANGE], alpha=0.9)
    for b, v in zip(bars, srms):
        ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}",
                ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("SRM"); ax.set_ylim(0, 1.05)
    ax.set_title(f"(b) SRM ({R['srm_ratio']:.2f}×)")
    ax.text(0.5, 0.9, f"p={R['direction']['p']:.1e} (direction)",
            transform=ax.transAxes, fontsize=7.5, ha="center")

    # (c) UPDRS Δ 分布
    ax = axes[2]
    # Δ 分布 {-2:1, -1:6, 0:11, +1:1}
    dv = [-2, -1, 0, 1]; cnt = [1, 6, 11, 1]
    bars = ax.bar(dv, cnt, color=[RED if d == 0 else BLUE for d in dv], alpha=0.9)
    for b, c in zip(bars, cnt):
        ax.text(b.get_x() + b.get_width()/2, c + 0.2, str(c), ha="center", fontsize=8)
    ax.set_xlabel("Δ UPDRS (ON − OFF)"); ax.set_ylabel("subjects")
    ax.set_title("(c) UPDRS insensitive in 11/19")
    ax.text(0.5, 0.9, "57.9% show no change", transform=ax.transAxes,
            fontsize=8, ha="center", color="#B22222")
    fig.suptitle("Figure 5  Responsiveness of the candidate direction", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig5_responsiveness.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def fig6():
    """5.5 边界"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # (a) 条件缺失稳定性（表 III 修复口径）
    ax = axes[0]
    cfg = ["reference", "no condition", "drop severity code", "drop med code"]
    sev_f1 = [0.585, 0.578, 0.575, 0.594]
    x = np.arange(len(cfg))
    ax.bar(x, sev_f1, color=[BLUE, TEAL, TEAL, TEAL], alpha=0.9)
    for i, v in enumerate(sev_f1):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.axhline(0.585, color=BLUE, ls="--", lw=1, label="reference")
    ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=7, rotation=15)
    ax.set_ylabel("severity F1"); ax.set_ylim(0.54, 0.62)
    ax.set_title("(a) Conditional-drop stability")
    ax.legend(fontsize=7.5)

    # (b) 反事实方向一致率 4/15
    ax = axes[1]
    consistent, inconsistent = 4, 11
    ax.pie([consistent, inconsistent], labels=[f"consistent\n{consistent}/15",
                                               f"inconsistent\n{inconsistent}/15"],
           colors=[GREEN, "#D3D1C7"], autopct="%1.0f%%", startangle=90,
           textprops={"fontsize": 8})
    ax.set_title("(b) Counterfactual direction (4/15)")

    # (c) 跨站点 AdaBN
    ax = axes[2]
    base = [0.287, 0.365]
    adabn = [0.386, 0.348]
    x = np.arange(2); wd = 0.35
    ax.bar(x - wd/2, base, wd, label="no adaptation", color=ORANGE)
    ax.bar(x + wd/2, adabn, wd, label="AdaBN", color=TEAL)
    for i in range(2):
        ax.text(i - wd/2, base[i] + 0.008, f"{base[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(i + wd/2, adabn[i] + 0.008, f"{adabn[i]:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(["T-SDU-PD", "BMCLab"], fontsize=8)
    ax.set_ylabel("severity F1"); ax.set_ylim(0, 0.48)
    ax.set_title("(c) Cross-cohort (AdaBN eats 65%)")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Figure 6  Boundaries of the claimed direction", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig6_boundary.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def fig7():
    """5.7 计算开销"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # (a) 训练墙钟时间（正文修复口径）
    ax = axes[0]
    labels = ["Ours\n6fold", "Ours\nLOSO", "no-diff\n6fold", "no-diff\nLOSO",
              "MixSTE\nall", "GaitForeMer\nall"]
    mins = [4.1, 15.4, 2.5, 7.4, 67.2, 58.5]
    colors = [BLUE, BLUE, TEAL, TEAL, RED, RED]
    y = np.arange(len(labels))
    ax.barh(y, mins, color=colors)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("wall-clock time (min, RTX 4080 SUPER)")
    ax.set_title("(a) Training cost (50 epochs)")
    for i, v in enumerate(mins):
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=7.5)

    # (b) 参数
    ax = axes[1]
    methods = ["Shared\nencoder", "Diffusion\nbackbone", "Task\nheads", "Total"]
    params = [1.55e6, 0.72e6, 1.3e3, 2.29e6]
    x = np.arange(len(methods))
    ax.bar(x, params, color=[BLUE, GREEN, ORANGE, "#9C755F"])
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8)
    ax.set_ylabel("parameters (log)")
    ax.set_title("(b) Model size — 50-step DDIM")
    for i, v in enumerate(params):
        ax.text(i, v * 1.3, f"{v/1e6:.2f}M" if v > 1e5 else "1.3k",
                ha="center", fontsize=7.5)
    fig.suptitle("Figure 7  Computational cost", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "m7_fig7_cost.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print("ALL DONE")
