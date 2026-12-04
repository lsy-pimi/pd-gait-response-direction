# -*- coding: utf-8 -*-
"""Fig. 2 (conceptual, no measured data): (a) descriptor groups, (b) derivation of the direction, (c) intended use."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc, Rectangle

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'svg.fonttype': 'path'})
BLUE, BLUE_L, GREY, DARK = '#2f6da8', '#9dbfdd', '#4f4f4f', '#1a1a1a'
W, H = 100, 42
fig = plt.figure(figsize=(7.2, 7.2 * H / W), dpi=600)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()

def panel_title(x, y, s):
    ax.text(x, y, s, ha='left', va='center', fontsize=7.8, fontweight='bold', color=DARK)

# ---------------- (a) descriptor groups ----------------
panel_title(0.5, H - 2.0, '(a) 15 continuous gait descriptors')
groups = [('Rhythm', 'cadence, step time'),
          ('Amplitude', 'step length (mean, SD), step width (mean, SD),\nfoot clearance, arm swing'),
          ('Speed', 'walking speed'),
          ('Stability', 'margin of stability (min, SD),\nstride-time CV'),
          ('Symmetry and posture', 'step-length asymmetry, trunk flexion,\nhead range')]
y = H - 4.0
h = 6.0
for g, items in groups:
    ax.add_patch(FancyBboxPatch((0.5, y - h), 33, h - 0.4, boxstyle='round,pad=0,rounding_size=0.6', fc='#eaf1f8', ec='#7a9cc0', lw=0.7))
    ax.text(1.5, y - 1.3, g, ha='left', va='center', fontsize=7.2, fontweight='bold', color=DARK)
    ax.text(1.5, y - 3.7, items, ha='left', va='center', fontsize=5.8, color=GREY, linespacing=1.15)
    y -= h
ax.text(0.5, 3.0, 'per 1 s window → averaged per walk → per subject and medication state',
        ha='left', va='center', fontsize=5.8, color=GREY, style='italic')

# ---------------- (b) derivation schematic ----------------
panel_title(36.5, H - 2.0, '(b) Derivation (schematic)')
a = fig.add_axes([36.5 / W, 1.5 / H, 27.0 / W, 36.5 / H])
a.set_facecolor('white')
rng = np.random.default_rng(2)
n = 16
ang = np.radians(rng.normal(5, 22, n)); ln = rng.uniform(0.55, 1.0, n)
for th, L in zip(ang, ln):
    a.annotate('', xy=(L * np.cos(th), L * np.sin(th)), xytext=(0, 0),
               arrowprops=dict(arrowstyle='-|>', color=BLUE_L, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
thm, Lm = np.radians(2), 0.78
a.annotate('', xy=(Lm * np.cos(thm), Lm * np.sin(thm)), xytext=(0, 0),
           arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2.0, mutation_scale=11, shrinkA=0, shrinkB=0))
t = np.linspace(0, 2 * np.pi, 200)
a.plot(np.cos(t), np.sin(t), ls=(0, (3, 2)), lw=0.7, color=GREY)
a.plot([0, np.cos(thm)], [0, np.sin(thm)], color=BLUE, lw=0.9, ls=':')
a.plot(np.cos(thm), np.sin(thm), 'o', ms=4, color=BLUE)
a.set_xlim(-1.25, 1.35); a.set_ylim(-1.15, 1.75); a.set_aspect('equal'); a.set_axis_off()
a.text(-1.2, 1.7, 'Δ$_1$ … Δ$_{16}$: ON − OFF differences of the 16\npaired subjects (one arrow each)',
       ha='left', va='top', fontsize=5.8, color=GREY, linespacing=1.15)
a.text(Lm * np.cos(thm) - 0.08, Lm * np.sin(thm) - 0.17, 'mean Δ', ha='right', va='top', fontsize=6.6, color=BLUE, fontweight='bold')
a.text(1.0, -1.08, 'w = mean Δ / ‖mean Δ‖', ha='center', va='bottom', fontsize=6.6, color=BLUE, fontweight='bold')
a.text(-1.22, -1.08, 'unit circle', ha='left', va='bottom', fontsize=5.8, color=GREY, style='italic')
# lock badge
cx, cy = 0.95, 0.72
a.add_patch(Arc((cx, cy + 0.08), 0.28, 0.32, theta1=180, theta2=360, ec=BLUE, lw=1.4))
a.add_patch(Rectangle((cx - 0.2, cy - 0.2), 0.4, 0.32, fc=BLUE, ec=BLUE))
a.text(cx + 0.3, cy - 0.05, 'frozen:\nμ, σ, w', ha='left', va='center', fontsize=6.0, color=BLUE)

# ---------------- (c) intended use ----------------
panel_title(66.5, H - 2.0, '(c) Intended use (schematic)')
c = fig.add_axes([66.5 / W, 4.0 / H, 32.5 / W, 34.0 / H])
c.set_facecolor('white')
c.axvspan(-0.27, 0.27, color='#f2c9c9', alpha=0.8, lw=0)
c.axvline(0, color='black', lw=0.7)
c.axhline(0.46, color='#555555', lw=1.1)
for off, on, col in [(0.08, 0.20, BLUE_L), (0.62, 0.98, BLUE), (1.45, 2.10, BLUE)]:
    c.annotate('', xy=(on, 0.46), xytext=(off, 0.46), arrowprops=dict(arrowstyle='-|>', color=col, lw=2.0, shrinkA=5, shrinkB=0))
    c.plot(off, 0.46, 'o', color=GREY, ms=6, zorder=4); c.plot(on, 0.46, 'o', color=col, ms=6, zorder=4)
    c.text((on + off) / 2, 0.52, 'Δ', ha='center', va='bottom', fontsize=8)
c.text(-1.62, 0.40, 'OFF-like score', fontsize=6.2, va='top', color=GREY)
c.text(2.45, 0.40, 'ON-like score', fontsize=6.2, va='top', ha='right', color=GREY)
c.text(-0.33, 0.06, '±MDC95\n0.27 z', fontsize=6.2, ha='right', va='bottom', color='#8a2b2b')
c.text(2.45, 0.98, 'grey: OFF score; coloured: ON score\nΔ: within-subject response, detected\nonly if it exceeds the MDC95 band',
       fontsize=5.8, va='top', ha='right', color=GREY, linespacing=1.15)
c.set_xlim(-1.7, 2.5); c.set_ylim(0.0, 1.0); c.set_yticks([]); c.set_xticks([-1, 0, 1, 2])
c.tick_params(labelsize=6.2, length=2)
c.set_xlabel('Direction score (z units of the derivation population)', fontsize=6.2, labelpad=2)
c.spines['left'].set_visible(False); c.spines['top'].set_visible(False); c.spines['right'].set_visible(False)

for out in sys.argv[1:]:
    fig.savefig(out, dpi=600 if out.endswith('.png') else None, facecolor='white')
    print('saved', out)
