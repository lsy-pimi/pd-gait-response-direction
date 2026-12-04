# -*- coding: utf-8 -*-
"""重画图 2：15 个分量的冻结权重 + 受试者级 bootstrap 95% 区间，并给出轴余弦的 bootstrap 分布。

对应审稿意见“方向权重的 bootstrap 稳定性如何？请提供分布而不只是余弦相似度”。
"""
import paths as _paths
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p5_treatment_axis as P5  # noqa: E402

ROOT = str(_paths.REPO)
EXTRA = json.load(open(os.path.join(HERE, "results", "metrology_extra.json"), encoding="utf-8"))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, GRAY, RED = "#2F5E8C", "#9AA5B1", "#A33B3B"

feats = EXTRA["axis_bootstrap"]["features"]
names = [f["feature"] for f in feats][::-1]
w = np.array([f["w"] for f in feats])[::-1]
lo = np.array([f["lo"] for f in feats])[::-1]
hi = np.array([f["hi"] for f in feats])[::-1]
sig = (lo > 0) | (hi < 0)

# bootstrap 余弦分布：直接读 metrology_extra 保存的数组，保证图与正文同源
cos = np.load(os.path.join(HERE, "results", "axis_cos_boot.npy"))
med = float(np.median(cos))
lo95, hi95 = [float(x) for x in np.percentile(cos, [2.5, 97.5])]

fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
y = np.arange(len(names))
ax.barh(y, w, color=[BLUE if s else GRAY for s in sig], height=0.62, zorder=2)
ax.errorbar(w, y, xerr=[w - lo, hi - w], fmt="none", ecolor="#333", elinewidth=1.0,
            capsize=2.5, zorder=3)
ax.axvline(0, color="#555", lw=0.9, ls="--", zorder=1)
ax.set_yticks(y)
ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=7.8)
ax.set_xlabel("frozen axis weight (unit norm), bootstrap 95% CI")
ax.set_title("(a) Axis weights with subject-level bootstrap CI", fontsize=9, loc="left")
for yi, (wi, s) in enumerate(zip(w, sig)):
    if abs(wi) > 0.05:
        ax.text(max(hi[yi], 0.0) + 0.03, yi, f"{wi:+.3f}", va="center",
                ha="left", fontsize=7, color="#222")
ax.set_xlim(-0.45, 1.0)
ax.set_xlabel("frozen axis weight (unit norm), bootstrap 95% CI\ndark: CI excludes zero (2/15);  grey: sign not identifiable (11/15)",
             fontsize=7.6)

ax = axes[1]
ax.hist(cos, bins=36, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.4)
med = np.median(cos)
lo95, hi95 = np.percentile(cos, [2.5, 97.5])
for v, ls in [(med, "-"), (lo95, "--"), (hi95, "--")]:
    ax.axvline(v, color=RED if ls == "-" else "#666", lw=1.2, ls=ls)
ax.set_xlabel("cosine similarity between bootstrap axis and frozen axis")
ax.set_ylabel("bootstrap replicates")
ax.set_title("(b) Stability of the axis direction (B = 2 000)", fontsize=9, loc="left")
ax.text(0.03, 0.95, f"median {med:.3f}\n95% CI {lo95:.3f}–{hi95:.3f}",
        transform=ax.transAxes, va="top", fontsize=7.8, color="#333")

fig.tight_layout()
out = os.path.join(ROOT, "fig", "m7_fig2_direction_v2.png")
fig.savefig(out, dpi=220, bbox_inches="tight")
print("saved", out)
