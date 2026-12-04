# -*- coding: utf-8 -*-
"""Supplementary Fig. H1 (boundaries of the conditional platform and cross-site transfer);
same data as make_rev10_figures.fig6."""
import os, json, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.environ.get('PDRD_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ADB = json.load(open(os.path.join(ROOT, 'code', 'carepd', 'results', 'adapt_baselines.json'), encoding='utf-8'))['summary']

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 600, "legend.fontsize": 7})
BLUE, ORANGE, GREEN, TEAL = "#4C78A8", "#F58518", "#54A24B", "#72B7B2"
YL = "Severity macro-F1"

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
ax = axes[0]
cfg = ["Reference", "w/o condition", "w/o medication code", "One-hot", "w/o feature task"]
m = [0.585, 0.578, 0.594, 0.561, 0.582]; s = [0.011, 0.020, 0.018, 0.006, 0.019]
x = np.arange(len(cfg))
ax.bar(x, m, yerr=s, color=[BLUE] + [TEAL] * 4, width=0.62, capsize=2.5, error_kw=dict(lw=0.8))
for i, v in enumerate(m):
    ax.text(i, v + s[i] + 0.003, f"{v:.3f}", ha="center", fontsize=6.2)
ax.axhline(0.585, color=BLUE, ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=6.3, rotation=20, ha="right"); ax.set_ylabel(YL); ax.set_ylim(0.50, 0.635)
ax.set_title("(a) Condition and task removal (3 seeds)", loc="left", fontweight="bold")
ax = axes[1]
ax.pie([4, 11], labels=["Consistent 4/15", "Inconsistent 11/15"], colors=[GREEN, "#D9D7CE"], autopct="%1.0f%%", startangle=90,
       textprops={"fontsize": 7}, wedgeprops=dict(ec="white"))
ax.set_title("(b) Counterfactual edits: direction consistency", loc="left", fontweight="bold", fontsize=8)
ax = axes[2]
tg = ["T-SDU-PD", "BMCLab"]
base = [ADB[f"{t}|no_adapt"]["mean"] for t in tg]; base_s = [ADB[f"{t}|no_adapt"]["std"] for t in tg]
ada = [ADB[f"{t}|adabn"]["mean"] for t in tg]; ada_s = [ADB[f"{t}|adabn"]["std"] for t in tg]
x = np.arange(2); wd = 0.34
ax.bar(x - wd / 2, base, wd, yerr=base_s, color=ORANGE, capsize=2.5, label="No adaptation", error_kw=dict(lw=0.8))
ax.bar(x + wd / 2, ada, wd, yerr=ada_s, color=TEAL, capsize=2.5, label="AdaBN", error_kw=dict(lw=0.8))
for i in range(2):
    ax.text(i - wd / 2, base[i] + base_s[i] + 0.012, f"{base[i]:.3f}", ha="center", fontsize=6.3)
    ax.text(i + wd / 2, ada[i] + ada_s[i] + 0.012, f"{ada[i]:.3f}", ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels(tg); ax.set_ylabel(YL); ax.set_ylim(0, 0.56)
ax.legend(loc="upper left", ncol=2)
ax.set_title("(c) Cross-site transfer (source PD-GaM, 5 seeds)", loc="left", fontweight="bold", fontsize=8)
fig.tight_layout(w_pad=1.2)
png = os.path.join(ROOT, 'figH1_boundaries.png')
fig.savefig(png, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
svg = os.path.join(ROOT, 'figH1_boundaries.svg')
print("saved", png)

