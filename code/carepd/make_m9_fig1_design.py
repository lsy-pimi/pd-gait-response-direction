# -*- coding: utf-8 -*-
"""重建图 1：研究设计与数据隔离流程（测量学定位，审稿修订版）。

六个分区：A 数据与配对 → B 受试者级隔离 → C 导出并冻结 → D 四层分析单位
          → E COSMIN 评估 → F 平台与边界。
输出：fig/method_fig1_v2.png / .pdf
"""
import paths as _paths
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = str(_paths.REPO)
FIG = os.path.join(ROOT, "fig")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})

BLUE = "#2F5E8C"; RED = "#A33B3B"; ORANGE = "#BF7420"; PURPLE = "#6A4C93"
GRAY = "#5F6368"; GREEN = "#3D7A5A"
C_BOX = {"A": "#EAF1FB", "B": "#E9F2EC", "C": "#E9F2EC",
         "D": "#F1EAF7", "E": "#F1EAF7", "F": "#FCEEEC"}
C_EDGE = {"A": BLUE, "B": GREEN, "C": GREEN, "D": PURPLE, "E": PURPLE, "F": RED}

fig, ax = plt.subplots(figsize=(11.4, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 71); ax.axis("off")


def panel(x, y, w, h, title, key, subtitle=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.55,rounding_size=1.4",
                                facecolor=C_BOX[key], edgecolor=C_EDGE[key], linewidth=1.1, zorder=0))
    ax.text(x + 1.4, y + h - 2.0, title, fontsize=8.8, fontweight="bold",
            color=C_EDGE[key], va="top", zorder=3)
    top = y + h - 4.3
    if subtitle:
        ax.text(x + 1.4, top, subtitle, fontsize=6.4, color="#555", va="top", zorder=3)
        top -= 3.0
    return top


def body(x, y_top, lines, fs=6.3, lh=1.95, color="#333"):
    for j, line in enumerate(lines):
        if line.startswith("*"):
            ax.text(x + 1.4, y_top - j * lh, line[1:], fontsize=fs, color=color,
                    va="top", zorder=3, fontweight="bold")
        elif line.startswith("-"):
            ax.text(x + 1.9, y_top - j * lh, "· " + line[1:], fontsize=fs, color=color,
                    va="top", zorder=3)
        else:
            ax.text(x + 1.4, y_top - j * lh, line, fontsize=fs, color=color, va="top", zorder=3)


def arrow(x1, y1, x2, y2, color="#7A7A7A", ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls, zorder=2))


# ---------------- 上排 ----------------
panel(1.5, 36.5, 30.5, 27.5, "A  Data and paired design", "A")
body(1.5, 57.0, [
    "*CARE-PD (9 cohorts, 362 subjects)",
    "-BMCLab: 23 subjects / 781 walks,",
    " optical mocap, ON + OFF, UPDRS-gait",
    "-19 subjects with complete ON/OFF pairs",
    "  (16 in the training folds derive w)",
    "-E-LC: 17 external ON/OFF pairs, no",
    "  severity label, read-only projection",
    "-PD-GaM, 3DGait: severity anchoring only",
    "*No subject appears in two folds",
], fs=6.2, lh=1.95)

panel(34.5, 36.5, 30.5, 27.5, "B  Subject-level isolation", "B")
body(34.5, 57.0, [
    "*Official subject-wise splits",
    "-6-fold + leave-one-subject-out (LOSO)",
    "-Fold membership decided by subject ID,",
    "  never by window or walk",
    "-Windows inherit the subject label;",
    "  test-subject windows never enter",
    "  training or condition sampling",
    "*Fail-fast assertions",
    "-train ∩ test = ∅; condition pool ⊂ train",
    "-Frozen budget 50 epochs, seeds 0/1/2",
], fs=6.2, lh=1.95)

panel(67.5, 36.5, 31.0, 27.5, "C  Derive, then freeze", "C")
body(67.5, 57.0, [
    "*Within-subject difference (real pairs)",
    "-per subject: ON mean minus OFF mean",
    "-w = average of these differences, unit norm",
    "-z-score: training-fold μ, σ only",
    "*Frozen object = {w, μ, σ}",
    "-no model output enters w",
    "-no re-estimation in any other cohort",
    "-score s(x) = z(x)·w",
    "*Effective dimension 13/15",
    "-speed, stride_cv degenerate in BMCLab",
], fs=6.2, lh=1.95)

arrow(32.2, 50.2, 34.3, 50.2)
arrow(65.2, 50.2, 67.3, 50.2)

# ---------------- 下排 ----------------
panel(1.5, 5.5, 30.5, 27.0, "D  Four analysis levels", "D")
body(1.5, 26.0, [
    "*Window (30 frames, stride 10)",
    "-4,502 windows; descriptive only,",
    "  no p value is ever computed here",
    "*Walk segment (781 walks)",
    "-unit of all metrology estimates",
    "-ICC, SEM, MDC95, Bland–Altman",
    "*Subject (19 pairs; 16 derivation)",
    "-unit of inference and bootstrap",
    "*Cohort (BMCLab, PD-GaM, 3DGait)",
    "-random-effects pooling of β",
], fs=6.2, lh=1.9)

panel(34.5, 5.5, 30.5, 27.0, "E  COSMIN evaluation", "E")
body(34.5, 26.0, [
    "*Reliability (same state, across walks)",
    "-ICC(2,1) 0.895 ON / 0.874 OFF",
    "-SEM 0.443 / 0.414 z",
    "-MDC95: walk 1.23 / 1.15; subject mean",
    "  0.28 / 0.27 z",
    "*Validity",
    "-anchor β = −0.56 (I² = 87.8%)",
    "-LOSO axis cosine 0.995; bootstrap 0.95",
    "-E-LC read-only SRM 1.06 (single cohort)",
    "*Responsiveness",
    "-SRM 0.839 vs 0.539; detection 78.9/36.8%",
], fs=6.2, lh=1.9)

panel(67.5, 5.5, 31.0, 27.0, "F  Testbed and boundaries", "F")
body(67.5, 26.0, [
    "*Conditional diffusion = tested testbed",
    "-severity F1 0.597 vs 0.593 without it",
    "-no measurable net benefit",
    "*Counterfactual edit",
    "-4/15 features flip in the expected",
    "  direction; no stable noise-to-sample",
    "*Cross-site",
    "-AdaBN recovers most of the gap;",
    "  naive pooling fails",
    "*Claim: candidate direction, not a",
    "  validated clinical or drug biomarker",
], fs=6.2, lh=1.9)

arrow(32.2, 19.0, 34.3, 19.0)
arrow(65.2, 19.0, 67.3, 19.0)
arrow(83.0, 36.3, 83.0, 32.8, color=GREEN, ls=(0, (4, 2)))
ax.text(84.2, 34.4, "frozen score, read-only", fontsize=6.0, color=GREEN, va="center")
arrow(17.0, 36.3, 17.0, 32.8, color=PURPLE, ls=(0, (4, 2)))
ax.text(18.2, 34.4, "same score for all levels", fontsize=6.0, color=PURPLE, va="center")

# 顶部说明条
ax.text(50, 68.2, "Study design: one frozen direction, subject-level inference, explicit evidence boundaries",
        fontsize=9.2, fontweight="bold", ha="center", color="#222")
ax.text(50, 1.8, "Main claim: within-subject responsiveness of a candidate direction  |  "
                 "the generative model serves as a testbed and shows no net discrimination gain",
        fontsize=8.0, ha="center", color="#333")

fig.savefig(os.path.join(FIG, "method_fig1_v2.png"), bbox_inches="tight", dpi=220)
fig.savefig(os.path.join(FIG, "method_fig1_v2.pdf"), bbox_inches="tight")
print("saved", os.path.join(FIG, "method_fig1_v2.png"))
