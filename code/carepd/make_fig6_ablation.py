# -*- coding: utf-8 -*-
"""重画图 6（5.2 消融效应），与图 7/8/9 统一英文标签风格。
数据全部来自正文表 10 的"已测"行（Δ = 变体 − 参照）。
"""
import paths as _paths
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = str(_paths.REPO)
FIG = os.path.join(ROOT, "fig")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})

BLUE, ORANGE, GREEN = "#4C78A8", "#F58518", "#54A24B"


def barpanel(ax, labels, vals, sigmas, colors, xlabel, title, xlim):
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0, color="gray", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=10)
    ax.set_xlim(*xlim)
    for i, (v, s) in enumerate(zip(vals, sigmas)):
        off = 0.004 if v >= 0 else -0.004
        ha = "left" if v >= 0 else "right"
        txt = f"{v:+.3f}" + (f" ({s:+.1f}σ)" if s is not None else "")
        ax.text(v + off, i, txt, va="center", ha=ha, fontsize=7.5)


def main():
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 10))

    # (a) 严重度 F1 的 Δ（相对各自参照）
    barpanel(axes[0],
        ["severity only (BMCLab)", "severity+feature (BMCLab)",
         "severity only (PD-GaM)", "+ PCGrad (PD-GaM)"],
        [0.001, 0.004, -0.004, 0.002],
        [0.1, 0.6, -2.0, 1.0],
        [BLUE, BLUE, ORANGE, ORANGE],
        r"$\Delta$ severity F1 (variant − reference)",
        "(a) Severity F1 — BMCLab 3-task ref / PD-GaM 2-task ref",
        (-0.012, 0.016))

    # (b) 连续特征 ρ 的 Δ
    barpanel(axes[1],
        ["feature only (BMCLab)", "severity+feature (BMCLab)",
         "+ PCGrad (PD-GaM)"],
        [0.084, 0.032, 0.004],
        [21.0, 8.0, 0.4],
        [BLUE, BLUE, ORANGE],
        r"$\Delta$ feature $\rho$ (variant − reference)",
        "(b) Continuous feature correlation",
        (0.0, 0.10))

    # (c) p_uncond 相对 p=0.5 的 Δ（单种子，只标 Δ 不标 σ）
    barpanel(axes[2],
        ["p=0 · severity F1", "p=0 · medication F1",
         "p=1 · severity F1", "p=1 · medication F1"],
        [-0.014, -0.001, 0.003, 0.005],
        [None, None, None, None],
        [GREEN] * 4,
        r"$\Delta$ vs p=0.5 (single seed)",
        "(c) Conditional-dropout probability (relative to p=0.5)",
        (-0.020, 0.012))

    fig.suptitle("Figure 2  Ablation effects — 3-seed $\sigma$ for reference; p-drops are single-seed (Δ only)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIG, "fig6_ablation_delta.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
