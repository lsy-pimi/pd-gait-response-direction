# -*- coding: utf-8 -*-
"""重建图 1 方法框架图 —— 在旧版视觉语言基础上改为测量学定位。

保留：分区卡片(A/B/C/D/E)、配色、火柴人、实线箭头、字体层级。
改变叙事：从"条件扩散生成+反事实算子"改为"真实配对→冻结方向→信度/效度/响应性→边界"。
输出：fig/method_fig1.png / .pdf / .svg（覆盖旧图，原图已由 manuscript-7 备份保留）
"""
import paths as _paths
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = str(_paths.REPO)
FIG = os.path.join(ROOT, "fig")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})

BLUE = "#2F5E8C"; RED = "#A33B3B"; ORANGE = "#BF7420"; PURPLE = "#6A4C93"
GRAY = "#5F6368"; GREEN = "#3D7A5A"
C_BOX = {"A": "#EAF1FB", "B": "#E9F2EC", "C": "#F1EAF7", "D": "#FCEEEC", "E": "#F6F2E8"}
C_EDGE = {"A": BLUE, "B": GREEN, "C": PURPLE, "D": RED, "E": ORANGE}

fig, ax = plt.subplots(figsize=(11.6, 8.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 72); ax.axis("off")


def panel(x, y, w, h, title, key, subtitle=None):
    """画一个主分区卡片，返回内部可用 top。"""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
                         facecolor=C_BOX[key], edgecolor=C_EDGE[key],
                         linewidth=1.1, zorder=0)
    ax.add_patch(box)
    ax.text(x + 1.6, y + h - 2.2, title, fontsize=9.5, fontweight="bold",
            color=C_EDGE[key], va="top", zorder=3)
    top = y + h - 4.6
    if subtitle:
        ax.text(x + 1.6, top, subtitle, fontsize=7.2, color="#444", va="top", zorder=3)
        top -= 3.6
    return top


def subbox(x, y, w, h, title, body, edge=BLUE, fill="#FFFFFF", fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.28,rounding_size=0.8",
                                facecolor=fill, edgecolor=edge,
                                linewidth=0.8, zorder=1))
    ax.text(x + 0.9, y + h - 0.75, title, fontsize=fs + 0.4,
            fontweight="bold", color=edge, va="top", zorder=3)
    # 正文从标题下方固定间距开始，向下等距排布
    line_h = 1.25
    start = y + h - 2.5
    for j, line in enumerate(body):
        ax.text(x + 0.9, start - j * line_h, line, fontsize=fs - 0.5,
                color="#333", va="center", zorder=3)


def stick(x, y, s=1.0, color="#8A9AA8"):
    """画一个简化火柴人。"""
    ax.add_patch(plt.Circle((x, y + 2.7 * s), 0.55 * s, fill=False, ec=color, lw=1.1, zorder=3))
    ax.plot([x, x], [y + 2.15 * s, y + 0.9 * s], color=color, lw=1.1, zorder=3)
    ax.plot([x - 0.5 * s, x + 0.5 * s], [y + 1.85 * s, y + 1.85 * s], color=color, lw=1.0, zorder=3)
    ax.plot([x, x - 0.45 * s], [y + 0.9 * s, y], color=color, lw=1.0, zorder=3)
    ax.plot([x, x + 0.45 * s], [y + 0.9 * s, y], color=color, lw=1.0, zorder=3)


def arrow(x1, y1, x2, y2, color="#666", style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, zorder=2))


# ==================== A 真实配对监督 ====================
top = panel(1.5, 47.0, 30.0, 22.0, "A   Paired ON/OFF supervision", "A")
stick(9.0, top - 0.6, 1.35, BLUE); stick(22.0, top - 0.6, 1.35, RED)
ax.text(9.0, top - 3.1, "OFF", fontsize=8, fontweight="bold", color=BLUE, ha="center")
ax.text(22.0, top - 3.1, "ON", fontsize=8, fontweight="bold", color=RED, ha="center")
arrow(11.2, top - 1.2, 19.8, top - 1.2, color="#888", lw=1.0)
ax.text(15.5, top - 4.6, "same subject, same session", fontsize=6.6,
        color="#555", ha="center")
ax.text(2.6, top - 7.2, "real within-subject difference; no model readout",
        fontsize=6.7, color="#333")
ax.text(2.6, top - 9.2, "19 paired subjects (BMCLab); 16 for direction",
        fontsize=6.8, color="#333")
ax.text(2.6, top - 11.2, "Unpaired prior: CARE-PD (9 cohorts, 362 subjects)",
        fontsize=6.5, color="#555")
ax.text(2.6, top - 13.2, "single-state clips → prior (not used here)",
        fontsize=6.5, style="italic", color="#777")

# ==================== B 冻结方向导出 ====================
top = panel(33.5, 47.0, 31.0, 22.0, "B   Frozen direction", "B",
            subtitle="from real paired differences only")
subbox(35.0, top - 9.0, 12.6, 8.6, "Difference",
       ["Δ_i = mean(f_ON) − mean(f_OFF)",
        "w = mean(Δ_i)/‖mean(Δ_i)‖",
        "15-dim, unit norm"], edge=GREEN, fs=6.9)
subbox(49.1, top - 9.0, 13.8, 8.6, "Frozen readout",
       ["s(x) = z(x) · w",
        "z: trained-fold stats",
        "read-only across cohorts"], edge=GREEN, fs=6.9)
arrow(47.6, top - 4.7, 49.1, top - 4.7, color=GREEN)
ax.text(35.0, top - 11.2, "No model readout enters w → leak-free",
        fontsize=6.7, color="#444", style="italic")
ax.text(35.0, top - 13.2, "Top weights: arm_swing +0.816, foot_lift +0.429",
        fontsize=6.5, color="#555")

# ==================== C 三层测量学评估 ====================
top = panel(66.5, 47.0, 32.0, 22.0, "C   Metrological evaluation", "C",
            subtitle="COSMIN: reliability → validity → responsiveness")
subbox(68.0, top - 6.8, 29.0, 5.8, "C1  Reliability",
       ["ICC(1,1) 0.885/0.856 · ICC(2,1) 0.895/0.874",
        "SEM 0.443/0.414 · MDC95 1.227/1.148 z"], edge=PURPLE, fs=6.6)
subbox(68.0, top - 13.2, 29.0, 5.8, "C2  Validity",
       ["anchoring β = −0.563 z (random effects)",
        "LOSO cosine 0.995 · E-LC SRM 1.056"], edge=PURPLE, fs=6.6)
subbox(68.0, top - 19.6, 29.0, 5.8, "C3  Responsiveness",
       ["SRM 0.839 vs 0.539 (1.56×)",
        "detection 78.9% vs 36.8%"], edge=PURPLE, fs=6.6)

# 上排到下排的箭头
arrow(48.5, 47.0, 48.5, 44.0, color="#888")
arrow(83.0, 47.0, 83.0, 44.0, color="#888")

# ==================== D 边界声明 ====================
top = panel(1.5, 5.5, 47.0, 37.0, "D   Evidence boundaries", "D",
            subtitle="what the direction is NOT")
subbox(3.0, top - 7.6, 19.4, 6.8, "Conditional mechanisms",
       ["no net gain in discrimination", "missing token ≈ unconditional"],
       edge=RED, fs=7.0)
subbox(24.6, top - 7.6, 21.8, 6.8, "Counterfactual fidelity",
       ["direction consistency only 4/15",
        "direction from real pairs, not generated"],
       edge=RED, fs=7.0)
subbox(3.0, top - 15.4, 19.4, 6.8, "Cross-site transfer",
       ["AdaBN eats ~65% of gap (zero cost)",
        "coordinate canonicalization required"],
       edge=RED, fs=7.0)
subbox(24.6, top - 15.4, 21.8, 6.8, "Sample size & anchors",
       ["16 subjects → wide bootstrap CI",
        "no external anchor beyond UPDRS-gait"],
       edge=RED, fs=7.0)
ax.text(3.0, top - 19.2, "Claim: candidate indicator, not a validated pharmacological biomarker",
        fontsize=7.4, color=RED, fontweight="bold")

# ==================== E 判别工作特性（降级） ====================
top = panel(50.5, 5.5, 48.0, 37.0, "E   Discriminative working characteristics", "E",
            subtitle="context only; not the main claim")
subbox(52.0, top - 8.4, 45.0, 7.6, "Three-task results (strict protocol)",
       ["severity F1 0.597 ± 0.020 (6-fold) · 0.524 ± 0.027 (LOSO)",
        "medication F1 0.557 ± 0.028 · feature rho 0.437 ± 0.012",
        "diffusion vs no-diff: 0.597 vs 0.593 (noise)"],
       edge=ORANGE, fs=7.0)
subbox(52.0, top - 16.8, 21.6, 6.8, "Baselines (same protocol)",
       ["RF 0.655 · MixSTE 0.589", "GaitForeMer 0.568"],
       edge=ORANGE, fs=7.0)
subbox(75.4, top - 16.8, 21.6, 6.8, "Design choices (abridged)",
       ["15-frame window: rho 0.312 (−0.125)",
        "TCN: −0.057 F1, +0.054 rho"],
       edge=ORANGE, fs=7.0)
ax.text(52.0, top - 20.6, "3DGait at chance (F1 0.243); leak ~0.99 scores voided",
        fontsize=7.0, color="#7a5a1e", fontweight="bold")

# 底部总体箭头：C → D/E 的归因
ax.text(50.0, 1.8, "Main claim: responsiveness of a candidate direction  |  model architecture serves as a testbed, not the contribution",
        fontsize=8.2, color="#333", ha="center", fontweight="bold")

for ext in ("png", "pdf", "svg"):
    out = os.path.join(FIG, "method_fig1." + ext)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("saved", out)
plt.close(fig)
