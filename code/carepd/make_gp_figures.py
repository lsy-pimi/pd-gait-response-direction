# -*- coding: utf-8 -*-
"""Gait & Posture 英文版图 1–6（英文标注、无内嵌图题，数字来源与中文版相同）。
图 1 研究设计示意图；图 2 方向定义；图 3 信度；图 4 效度；图 5 响应性；图 6 边界；图 7 补充分析。
"""
import os, sys, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p5_treatment_axis import load, FEAT_NAMES, derive_axis
from train_p1 import FOLD_DIR
from train_p2 import FIXED

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(HERE, "results")
FIG = os.path.join(ROOT, "fig", "gp")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "font.family": ["Arial", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 300, "legend.fontsize": 7})
BLUE, ORANGE, GREEN, RED, TEAL, GREY, PURPLE = "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#8C8C8C", "#B279A2"

MET = json.load(open(os.path.join(RES, "metrology.json"), encoding="utf-8"))
STAB = json.load(open(os.path.join(RES, "axis_stability_iccci.json"), encoding="utf-8"))
LOSO = json.load(open(os.path.join(RES, "loso_cosines.json"), encoding="utf-8"))
ANC = json.load(open(os.path.join(RES, "anchor.json"), encoding="utf-8"))["primary"]
SUP = json.load(open(os.path.join(RES, "revision9_supplement.json"), encoding="utf-8"))
ADB = json.load(open(os.path.join(RES, "adapt_baselines.json"), encoding="utf-8"))["summary"]

CN = {"cadence": "Cadence", "step_len_mean": "Mean step length", "step_len_std": "Step-length variability", "step_w_mean": "Mean step width", "step_w_std": "Step-width variability",
      "step_time": "Step time", "speed": "Gait speed", "foot_lift": "Foot clearance", "stoop": "Trunk flexion", "arm_swing": "Arm swing",
      "eMoS_min": "Minimum stability margin", "eMoS_std": "Stability-margin variability", "stride_cv": "Stride-time CV", "step_asym": "Step-length asymmetry", "head_range": "Head excursion"}
W3 = (7.2, 2.45)


def panel(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


def save(fig, name):
    out = os.path.join(FIG, name)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------- Fig. 1 study design (English, Gait & Posture)
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#444", fs=7.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color="#444", lw=0.9))

    ax.text(0.15, 9.75, "(a) Data and features", fontsize=8.5, fontweight="bold", va="top")
    box(0.15, 8.75, 9.7, 0.75,
        "CARE-PD public cohorts (SMPL parameters, resampled to 30 fps) → 1 s windows, 0.5 s stride → 15 gait features per window",
        "#EEF3F9")
    arrow(5, 8.7, 5, 8.3)

    ax.text(0.15, 8.3, "(b) Derivation and freezing of the direction (BMCLab training folds only, n = 19; 16 with ON/OFF pairs)", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 6.95, 3.0, 1.0, "Derivation set\nBMCLab training folds\n16 paired subjects", "#E8F1E4")
    box(3.55, 6.95, 3.0, 1.0, "Frozen standardisation\nμ, σ from all training-fold windows", "#FFF4E0")
    box(6.85, 6.95, 3.0, 1.0, "Frozen axis vector w\nmean paired ON−OFF difference,\nunit-normalised", "#FFF4E0")
    arrow(3.15, 7.45, 3.55, 7.45); arrow(6.55, 7.45, 6.85, 7.45)
    box(0.15, 5.75, 9.7, 0.9,
        "Evaluation set (axis no longer updated): BMCLab evaluation folds, 4 subjects (3 paired) → 19 paired subjects in total\n"
        "External cohorts: PD-GaM 30 and 3DGait 43 subjects (severity anchoring); E-LC 17 paired subjects (external responsiveness)",
        "#F3EAF5", fs=6.8)
    arrow(5, 6.9, 5, 6.7)

    ax.text(0.15, 5.45, "(c) Measurement assessment (COSMIN; unit of measurement: walking segment; unit of inference: subject)", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 4.15, 3.0, 1.1, "Reliability\nICC(2,1) 0.895 / 0.874\nSEM 0.443 / 0.414 z\nMDC95, segment 1.227 / 1.148 z", "#EEF3F9")
    box(3.55, 4.15, 3.0, 1.1, "Validity\nStandardised slope, 3 cohorts\npooled β = −0.712\n[−0.857, −0.567], I² = 0", "#EEF3F9")
    box(6.85, 4.15, 3.0, 1.1, "Responsiveness\nSRM 0.839 vs 0.539\nimproved detected 78.9% vs 36.8%\nMcNemar p = 0.021", "#EEF3F9")
    arrow(5, 5.73, 5, 5.58)

    ax.text(0.15, 3.85, "(d) Robustness and boundaries", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 2.65, 4.7, 0.95, "Leave-one-subject-out cross-fitting (16)\nAUC 0.732 ± 0.236, detection 81.2%", "#FBE9E7")
    box(5.15, 2.65, 4.7, 0.95, "Window length 1.5 / 2 / 3 s and corrected features\nAUC 0.758–0.813; axis cosine ≥ 0.877", "#FBE9E7")
    box(0.15, 1.45, 4.7, 0.95, "Detection at the MDC95 threshold\n52.6% vs 36.8%, McNemar p = 0.508", "#FBE9E7")
    box(5.15, 1.45, 4.7, 0.95, "Computable windows only (67.9%)\nSRM 0.974, detection 89.5%, AUC 0.809", "#FBE9E7")
    arrow(5, 4.13, 5, 4.0)
    fig.tight_layout()
    save(fig, "fig1_design_en.png")


# ---------------------------------------------------------------- 图 2 方向定义
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.35, 1]})
    w = np.array(MET["axis"]["w"])
    order = np.argsort(-np.abs(w))[:8]
    ax = axes[0]
    y = np.arange(len(order))
    ax.barh(y, w[order], color=BLUE)
    ax.set_yticks(y); ax.set_yticklabels([CN[FEAT_NAMES[i]] for i in order]); ax.invert_yaxis()
    for i, v in zip(y, w[order]):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.5)
    ax.axvline(0, color="grey", lw=0.7)
    ax.set_xlim(-0.12, 0.95)
    ax.set_xlabel("Axis weight (unit vector)")
    panel(ax, "(a) Frozen axis weights (8 largest |w|)")
    ax = axes[1]
    cf = SUP["cross_fit"]
    ax.bar([0, 1], [MET["responsiveness"]["auc_within_subject"]["mean"], cf["auc_mean"]], color=[BLUE, TEAL], width=0.55,
           yerr=[[0.739 - STAB["bootstrap_axis"]["AUC"]["CI95"][0], 0], [0, 0]], capsize=3, error_kw=dict(lw=0.8))
    ax.errorbar([1], [cf["auc_mean"]], yerr=[[cf["auc_sd"]], [cf["auc_sd"]]], fmt="none", ecolor="grey", capsize=3, lw=0.8)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.text(-0.42, 0.52, "Chance level 0.5", ha="left", fontsize=6.5, color="#555")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Full axis\n19 paired subjects", "Cross-fitted\n16 derivation subjects"])
    ax.set_ylim(0.2, 1.0); ax.set_ylabel("Within-subject ON/OFF AUC")
    ax.text(0, 0.92, "0.739", ha="center", fontsize=7); ax.text(1, 0.92, "0.732 ± 0.236", ha="center", fontsize=7)
    panel(ax, "(b) Within-subject AUC")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2_direction_en.png")


# ---------------------------------------------------------------- 重算 BMCLab 段级数据（与 metrology_recompute 同口径）
mu, sigma, w, _ = derive_axis()
d, sc = load("BMCLab"), None
sc = ((d["feat"] - mu) / sigma) @ w
subj, med, sev, walk = d["subject"], d["medication"], d["severity"], d["walk"]
seg = {}
for s in np.unique(subj):
    for st in (0, 1):
        idx = np.where((subj == s) & (med == st))[0]
        if len(idx) == 0:
            continue
        wl_ = walk[idx]
        seg[(s, st)] = np.array([sc[idx][wl_ == k].mean() for k in np.unique(wl_)])
rng = np.random.default_rng(0)
within_m, within_d = [], []
for (s, st), v in seg.items():
    if len(v) >= 2:
        a, b = rng.choice(len(v), 2, replace=False)
        within_m.append((v[a] + v[b]) / 2); within_d.append(v[a] - v[b])
within_m, within_d = np.array(within_m), np.array(within_d)
on_s, off_s, up_on, up_off = [], [], [], []
for s in np.unique(subj):
    if (s, 0) in seg and (s, 1) in seg:
        on_s.append(seg[(s, 0)].mean()); off_s.append(seg[(s, 1)].mean())
        i = np.where(subj == s)[0]
        up_on.append(stats.mode(sev[i][med[i] == 0], keepdims=False).mode)
        up_off.append(stats.mode(sev[i][med[i] == 1], keepdims=False).mode)
dz = np.array(on_s) - np.array(off_s); du = np.array(up_on) - np.array(up_off)
assert abs(within_d.mean() - MET["bland_altman"]["within_state"]["bias"]) < 1e-6 and len(within_d) == MET["bland_altman"]["within_state"]["n"]
assert abs(dz.mean() - MET["responsiveness"]["direction"]["delta_mean"]) < 1e-6


# ---------------------------------------------------------------- 图 3 信度
def fig3():
    fig, axes = plt.subplots(1, 3, figsize=W3)
    ON, OFF = MET["within_state"]["ON"], MET["within_state"]["OFF"]
    ax = axes[0]
    x = np.arange(2); wd = 0.36
    b1 = ax.bar(x - wd / 2, [ON["icc11"], OFF["icc11"]], wd, color=BLUE, label="ICC(1,1)")
    b2 = ax.bar(x + wd / 2, [ON["icc21"]["icc_median"], OFF["icc21"]["icc_median"]], wd, color=GREEN, label="ICC(2,1)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(["ON", "OFF"]); ax.set_ylim(0.7, 0.98); ax.set_ylabel("ICC")
    ax.legend(loc="lower right", ncol=2)
    panel(ax, "(a) Between-segment agreement")
    ax = axes[1]
    mdc_w = [ON["mdc95_walk"], OFF["mdc95_walk"]]; mdc_s = [ON["mdc95_subject"], OFF["mdc95_subject"]]
    b1 = ax.bar(x - wd / 2, mdc_w, wd, color=ORANGE, label="MDC95 (segment)")
    b2 = ax.bar(x + wd / 2, mdc_s, wd, color=TEAL, label="MDC95 (subject mean)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=6.5)
    ax.text(0.5, 0.80, f"SEM = {ON['sem']:.3f} / {OFF['sem']:.3f} z", transform=ax.transAxes, ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["ON", "OFF"]); ax.set_ylabel("z units"); ax.set_ylim(0, 1.95)
    ax.legend(loc="upper center", ncol=2)
    panel(ax, "(b) Measurement error")
    ax = axes[2]
    ax.scatter(within_m, within_d, s=9, alpha=0.6, color=BLUE, edgecolor="none")
    b_ = within_d.mean(); sd = within_d.std(ddof=1)
    ax.axhline(b_, color=GREEN, lw=1.1, label=f"bias {b_:+.3f}")
    ax.axhline(b_ + 1.96 * sd, color=RED, ls="--", lw=0.8)
    ax.axhline(b_ - 1.96 * sd, color=RED, ls="--", lw=0.8, label=f"Limits of agreement [{b_ - 1.96 * sd:+.2f}, {b_ + 1.96 * sd:+.2f}]")
    ax.set_xlabel("Mean of two segments (z)"); ax.set_ylabel("Difference between two segments (z)"); ax.legend(loc="upper right")
    panel(ax, f"(c) Bland–Altman, same-state segments (n = {len(within_d)})")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_reliability_en.png")


# ---------------------------------------------------------------- 图 4 效度
def fig4():
    fig, axes = plt.subplots(1, 3, figsize=W3)
    ax = axes[0]
    names = ["BMCLab\n(n = 23)", "PD-GaM\n(n = 30)", "3DGait\n(n = 43)"]
    beta = [ANC["per_cohort"][c]["beta"] for c in ["BMCLab", "PD-GaM", "3DGait"]] + [ANC["pooled"]["beta"]]
    lo = [b - 1.96 * ANC["per_cohort"][c]["se"] for b, c in zip(beta[:3], ["BMCLab", "PD-GaM", "3DGait"])] + [ANC["pooled"]["lo"]]
    hi = [b + 1.96 * ANC["per_cohort"][c]["se"] for b, c in zip(beta[:3], ["BMCLab", "PD-GaM", "3DGait"])] + [ANC["pooled"]["hi"]]
    for i, (b, l, h) in enumerate(zip(beta, lo, hi)):
        c = RED if i == 3 else BLUE
        ax.plot([l, h], [i, i], "o-", color=c, ms=4, lw=1.1)
        ax.text(0.08, i, f"{b:+.3f} [{l:+.3f}, {h:+.3f}]", va="center", ha="left", fontsize=6.2, color=c)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels(names + ["Pooled\n(RE model)"]); ax.invert_yaxis()
    ax.set_xlim(-1.75, 2.1); ax.set_xticks([-1, -0.5, 0])
    ax.set_xlabel("Standardised regression coefficient β")
    ax.grid(axis="y", visible=False)
    panel(ax, f"(a) Anchoring, UPDRS gait item (I² = {ANC['pooled']['I2']:.0f}%)")
    ax = axes[1]
    vals = np.array([r["cosine"] for r in LOSO["values"]])
    ax.hist(vals, bins=np.linspace(0.98, 1.0, 9), color=TEAL, edgecolor="white")
    ax.axvline(LOSO["mean"], color=BLUE, lw=1.2, label=f"Mean {LOSO['mean']:.3f}")
    ax.set_xlim(0.98, 1.0); ax.set_xticks([0.98, 0.985, 0.99, 0.995, 1.0]); ax.set_xticklabels(["0.980", "0.985", "0.990", "0.995", "1.000"], fontsize=6.5)
    ax.set_xlabel("Cosine similarity vs full axis"); ax.set_ylabel("Subjects")
    ax.legend(loc="upper left")
    panel(ax, f"(b) Leave-one-out axis stability (n = {len(LOSO['values'])})")
    ax = axes[2]
    # E-LC：受试者级 SRM + bootstrap CI；BMCLab 同法
    de = load("E-LC"); sce = ((de["feat"] - mu) / sigma) @ w
    el = []
    for s in np.unique(de["subject"]):
        idx = de["subject"] == s
        on, off = idx & (de["medication"] == 0), idx & (de["medication"] == 1)
        if on.sum() and off.sum():
            el.append(sce[on].mean() - sce[off].mean())
    el = np.array(el)
    r2 = np.random.default_rng(0)

    def srm_ci(x, n=5000):
        bs = np.array([x[r2.integers(0, len(x), len(x))].mean() / (x[r2.integers(0, len(x), len(x))].std(ddof=1) + 1e-12) for _ in range(n)])
        return x.mean() / x.std(ddof=1), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    s_el, l_el, h_el = srm_ci(el); s_bm, l_bm, h_bm = srm_ci(dz)
    MEX = json.load(open(os.path.join(RES, "metrology_extra.json"), encoding="utf-8"))["srm_bootstrap"]
    s_bm, l_bm, h_bm = MEX["srm_dir"], MEX["srm_dir_lo"], MEX["srm_dir_hi"]
    for i, (m, l, h, c, lab) in enumerate([(s_el, l_el, h_el, RED, f"E-LC, external\n17 paired subjects"), (s_bm, l_bm, h_bm, GREEN, "BMCLab, internal\n19 paired subjects")]):
        ax.bar(i, m, color=c, width=0.55)
        ax.errorbar(i, m, yerr=[[m - l], [h - m]], color="black", capsize=3, lw=0.8)
        ax.text(i, m + 0.03, f"{m:.3f} [{l:.3f}, {h:.3f}]", ha="center", fontsize=6.5)
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["E-LC, external\n17 paired subjects", "BMCLab, internal\n19 paired subjects"])
    ax.set_ylabel("SRM"); ax.set_ylim(0, 2.45); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    panel(ax, "(c) ON/OFF SRM (95% CI)")
    OUT = dict(elc_srm=float(s_el), elc_ci=[float(l_el), float(h_el)], bmc_srm_ci=[float(l_bm), float(h_bm)], elc_n=int(len(el)))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_validity_en.png")
    return OUT


# ---------------------------------------------------------------- 图 5 响应性
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=W3)
    ax = axes[0]
    thr = [0.0, 0.25, 0.5, 0.8, 1.0]
    a_det = [float((dz > t).mean()) * 100 for t in thr]; u_det = float((du < 0).mean()) * 100
    ax.plot(thr, a_det, "o-", color=GREEN, lw=1.3, ms=4, label="Candidate direction")
    ax.axhline(u_det, color=RED, ls="--", lw=1.1, label="UPDRS gait item (36.8%)")
    ax.set_xlabel("Detection threshold (Δ > t, z units)"); ax.set_ylabel("Subjects with detected improvement (%)")
    ax.set_ylim(0, 100); ax.legend(loc="lower left")
    panel(ax, "(a) Detection rate vs threshold")
    ax = axes[1]
    sr_d, sr_u = dz.mean() / dz.std(ddof=1), abs(du.mean() / du.std(ddof=1))
    p_u = stats.ttest_1samp(du, 0).pvalue; p_d = stats.ttest_1samp(dz, 0).pvalue
    bars = ax.bar([0, 1], [sr_d, sr_u], color=[GREEN, ORANGE], width=0.55)
    for b, v, p in zip(bars, [sr_d, sr_u], [p_d, p_u]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}\np = {p:.3f}", ha="center", fontsize=6.5)
    ax.axhline(0.8, color="grey", ls=":", lw=0.8); ax.text(1.42, 0.8, "0.8", fontsize=6, color="#555", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Candidate direction", "UPDRS gait item"]); ax.set_ylim(0, 1.15); ax.set_ylabel("SRM")
    panel(ax, "(b) SRM (same 19 pairs)")
    ax = axes[2]
    dv = np.arange(-2, 2); cnt = [int((du == v).sum()) for v in dv]
    bars = ax.bar(dv, cnt, color=[RED if v == 0 else BLUE for v in dv], width=0.6)
    for b, c in zip(bars, cnt):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.2, str(c), ha="center", fontsize=7)
    ax.set_xticks(dv); ax.set_xlabel("ΔUPDRS (ON − OFF, points)"); ax.set_ylabel("Subjects"); ax.set_ylim(0, 13)
    ax.text(0.30, 0.93, f"{cnt[2]}/19 ({cnt[2] / 19:.1%}) unchanged", transform=ax.transAxes, ha="center", fontsize=7, color="#B22222")
    panel(ax, "(c) Distribution of the rating change")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_responsiveness_en.png")
    return dict(thresholds=thr, axis_det=a_det, updrs_det=u_det, du_counts=cnt, p_dir=float(p_d), p_updrs=float(p_u))


# ---------------------------------------------------------------- Fig. 6 supplementary analyses (English manuscript)
def fig7():
    fig, axes = plt.subplots(1, 3, figsize=W3, gridspec_kw=dict(width_ratios=[1.0, 0.9, 1.5]))
    ax = axes[0]
    tags = ["BMCLab", "BMCLab_win45", "BMCLab_win60", "BMCLab_win90"]
    xs = [1.0, 1.5, 2.0, 3.0]
    auc = [SUP["window_length"][t]["paired"]["auc_mean"] for t in tags]; sd = [SUP["window_length"][t]["paired"]["auc_sd"] for t in tags]
    cos = [SUP["window_length"][t]["cos_with_1s"] for t in tags]
    ax.errorbar(xs, auc, yerr=sd, fmt="o-", color=BLUE, capsize=2.5, lw=1.1, ms=4, label="Within-subject AUC (±SD)")
    ax2 = ax.twinx()
    ax2.plot(xs, cos, "s--", color=TEAL, lw=1.1, ms=4, label="Cosine vs the 1 s axis")
    ax2.set_ylim(0.76, 1.09); ax2.grid(False); ax2.set_ylabel("Cosine similarity", color=TEAL)
    for x_, c_ in zip(xs, cos):
        ax2.text(x_ + 0.07, c_ - 0.013, f"{c_:.3f}", ha="left", va="top", fontsize=6, color=TEAL)
    for x_, a_, s_ in zip(xs, auc, sd):
        ax.text(x_, a_ + s_ + 0.03, f"{a_:.3f}", ha="center", va="bottom", fontsize=6, color=BLUE)
    ax.axhline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["1", "1.5", "2", "3"]); ax.set_xlabel("Window length (s)"); ax.set_ylabel("AUC", color=BLUE); ax.set_ylim(0.15, 1.2); ax.set_xlim(0.7, 3.35)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6)
    panel(ax, "(a) Window-length robustness")
    ax = axes[1]
    wo = np.array(MET["axis"]["w"]); wc = np.array([SUP["corrected"]["axis"]["weights"][f] for f in FEAT_NAMES])
    order = [i for i in np.argsort(-np.abs(wo))[:6]]
    y = np.arange(len(order)); h = 0.38
    ax.barh(y - h / 2, wo[order], h, color=BLUE, label="Original axis")
    ax.barh(y + h / 2, wc[order], h, color=ORANGE, label="Corrected axis (with speed)")
    ax.set_yticks(y); ax.set_yticklabels([CN[FEAT_NAMES[i]] for i in order]); ax.invert_yaxis()
    ax.axvline(0, color="grey", lw=0.7); ax.set_xlabel("Axis weight"); ax.set_xlim(-0.1, 1.9); ax.legend(loc="upper right", fontsize=6)
    ax.text(0.98, 0.80, f"Cosine {SUP['corrected']['axis']['cos_with_original']:.3f}", transform=ax.transAxes, ha="right", fontsize=6.5)
    panel(ax, "(b) Original vs corrected axis")
    ax = axes[2]
    aS = {k: v["rows"][0] for k, v in SUP["anchor_state"].items() if v["rows"]}
    labs = ["All states\n(primary, n = 23)", "ON only\n(n = 22)", "OFF only\n(n = 20)", "Subject–state\n(42 points)"]
    bt = [aS[k]["beta"] for k in ["all", "on", "off", "subject_state"]]
    se = [aS[k]["se"] for k in ["all", "on", "off", "subject_state"]]
    for i, (b, s_) in enumerate(zip(bt, se)):
        ax.plot([b - 1.96 * s_, b + 1.96 * s_], [i, i], "o-", color=BLUE, ms=4, lw=1.1)
        ax.text(0.04, i, f"{b:+.3f} [{b - 1.96 * s_:+.3f}, {b + 1.96 * s_:+.3f}]", ha="left", va="center", fontsize=6)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xlim(-1.9, 2.9)
    ax.set_xticks([-1, -0.5, 0]); ax.set_xticklabels(["−1.0", "−0.5", "0"], fontsize=6.5)
    ax.set_xlabel("Standardised regression coefficient β (BMCLab)"); ax.grid(axis="y", visible=False)
    panel(ax, "(c) Anchoring by medication state")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig6_supplement_en.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); r4 = fig4(); r5 = fig5(); fig7()
    json.dump(dict(fig4=r4, fig5=r5), open(os.path.join(RES, "gp_figure_numbers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(r4); print(r5)
