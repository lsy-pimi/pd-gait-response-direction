# -*- coding: utf-8 -*-
"""Fig. 1 (v2): layered pipeline with real axis weights, schematic mini-panels and crisp 600-dpi output.
Panels (b), (e) are schematics without measured data; the weight strip in (c) uses the frozen weights of Fig. 2(b)."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'svg.fonttype': 'path'})
BLUE, BLUE_L, GREY, DARK, ROSE = '#2f6da8', '#9dbfdd', '#4f4f4f', '#1a1a1a', '#c0504d'
F, FT, FN = 7.2, 8.0, 6.3
W, H = 100, 63
fig = plt.figure(figsize=(7.2, 7.2 * H / W), dpi=600)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()

def card(x, y, w, h, fc, ec, r=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=0.7))
def stage_no(x, y, n, col):
    ax.add_patch(Circle((x, y), 1.25, fc=col, ec='none'))
    ax.text(x, y - 0.05, str(n), ha='center', va='center', fontsize=7, color='white', fontweight='bold')
def title(x, y, n, s, col):
    stage_no(x + 1.6, y, n, col)
    ax.text(x + 3.6, y - 0.05, s, ha='left', va='center', fontsize=FT, fontweight='bold', color=DARK)
def harrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=10, lw=1.0, color=DARK, shrinkA=0, shrinkB=0))
def inset(x, y, w, h, fc):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_facecolor(fc)
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
    a.spines['bottom'].set_color('#9a9a9a'); a.spines['bottom'].set_linewidth(0.5)
    a.tick_params(length=0, labelsize=FN + 0.4, pad=1.5)
    return a

# =================== Row 1: derivation (y 40-62) ===================
Y1, H1 = 40, 22
card(0.5, Y1, 23, H1, '#eaf1f8', '#7a9cc0')
card(26, Y1, 25, H1, '#e8f3ea', '#86b38f')
card(54, Y1, 24, H1, '#e8f3ea', '#86b38f')
card(81, Y1, 18.5, H1, '#f1eef7', '#a596c4')
title(0.5, Y1 + H1 - 2.6, 1, 'Data and features', BLUE)
title(26, Y1 + H1 - 2.6, 2, 'Paired difference', '#5e9a6a')
title(54, Y1 + H1 - 2.6, 3, 'Frozen axis', '#5e9a6a')
title(81, Y1 + H1 - 2.6, 4, 'Evaluation', '#7d6ba3')
harrow(23.6, 25.5, Y1 + H1 / 2); harrow(51.6, 53.5, Y1 + H1 / 2); harrow(78.6, 80.5, Y1 + H1 / 2)

# --- (1) skeleton sequence with window bracket ---
def walker(cx, cy, s, col=DARK, ph=0.0):
    sw = 0.55 * s * np.sin(ph)
    hip = (cx, cy - 0.3 * s); sho = (cx - 0.05 * s, cy + 1.0 * s)
    pts = {'h': (cx, cy + 1.6 * s), 'hip': hip, 'sho': sho,
           'kf': (cx + 0.45 * s + sw, cy - 1.1 * s), 'af': (cx + 0.8 * s + sw, cy - 1.85 * s),
           'kb': (cx - 0.6 * s - sw, cy - 1.0 * s), 'ab': (cx - 1.0 * s - sw, cy - 1.85 * s),
           'ef': (cx + 0.45 * s + sw, cy + 0.4 * s), 'hf': (cx + 0.3 * s + sw, cy - 0.2 * s),
           'eb': (cx - 0.65 * s - sw, cy + 0.4 * s), 'hb': (cx - 0.8 * s - sw, cy - 0.15 * s)}
    for a, b in [('hip', 'sho'), ('hip', 'kf'), ('kf', 'af'), ('hip', 'kb'), ('kb', 'ab'), ('sho', 'ef'), ('ef', 'hf'),
                 ('sho', 'eb'), ('eb', 'hb'), ('sho', 'h')]:
        ax.plot(*zip(pts[a], pts[b]), color=col, lw=0.9, solid_capstyle='round')
    ax.add_patch(Circle(pts['h'], 0.28 * s, fc=col, ec=col))
walker(7.0, Y1 + 13.3, 1.25, GREY, 0.3); walker(12.0, Y1 + 13.3, 1.25, DARK, 2.0); walker(17.0, Y1 + 13.3, 1.25, BLUE, 3.8)
ax.plot([4.6, 19.6], [Y1 + 10.8, Y1 + 10.8], color=BLUE, lw=0.8)
ax.plot([4.6, 4.6], [Y1 + 10.8, Y1 + 11.5], color=BLUE, lw=0.8); ax.plot([19.6, 19.6], [Y1 + 10.8, Y1 + 11.5], color=BLUE, lw=0.8)
ax.text(12.0, Y1 + 9.9, '1 s window · 0.5 s stride', ha='center', va='top', fontsize=FN + 0.3, color=BLUE)
for ytxt, s in [(Y1 + 7.2, 'CARE-PD public cohorts'), (Y1 + 4.6, '3D skeletons → 15 descriptors'),
                (Y1 + 2.2, 'window → walk → subject')]:
    ax.text(12.0, ytxt, s, ha='center', va='center', fontsize=F if ytxt > Y1 + 3 else FN + 0.3,
            color=DARK if ytxt > Y1 + 3 else GREY, style='normal' if ytxt > Y1 + 3 else 'italic')

# --- (2) paired OFF -> ON slope plot (schematic) ---
ax.text(29.6, Y1 + H1 - 5.2, 'Δ = ON − OFF, 16 paired subjects', ha='left', va='center', fontsize=F, color=DARK)
a = inset(28.5, Y1 + 6.5, 20, 8.9, '#e8f3ea')
rng = np.random.default_rng(11)
for i in range(16):
    off = rng.normal(0, 0.45); on = off + rng.normal(0.75, 0.45)
    a.annotate('', xy=(1, on), xytext=(0, off), arrowprops=dict(arrowstyle='-|>', color=BLUE_L if i % 3 else BLUE, lw=0.7,
                                                               mutation_scale=5, shrinkA=2, shrinkB=2))
    a.plot(0, off, 'o', ms=1.8, color=GREY); a.plot(1, on, 'o', ms=1.8, color=BLUE)
a.set_xlim(-0.5, 1.5); a.set_ylim(-1.6, 2.2); a.set_xticks([0, 1]); a.set_xticklabels(['OFF', 'ON'])
a.set_yticks([])
ax.text(38.5, Y1 + 3.3, 'BMCLab training folds', ha='center', va='center', fontsize=F)
ax.text(38.5, Y1 + 1.3, 'mean Δ, unit-normalised → w', ha='center', va='center', fontsize=F, color='#2f7a40', fontweight='bold')

# --- (3) frozen axis weight strip (real weights) ---
groups = [('Rhythm', [('Cadence', .126), ('Step time', .080)]),
          ('Amplitude', [('Step length', .274), ('Step length SD', -.001), ('Step width', .077), ('Step width SD', .005),
                         ('Foot clearance', .429), ('Arm swing', .816)]),
          ('Speed', [('Speed', .0)]),
          ('Stability', [('MoS min', -.029), ('MoS SD', -.075), ('Stride CV', .0)]),
          ('Symmetry', [('Step asymmetry', .112), ('Trunk flexion', .158), ('Head range', .055)])]
cmap = LinearSegmentedColormap.from_list('bw', ['#b8d4ea', '#2f6da8'])
vals = [v for _, g in groups for _, v in g]
vmax = max(abs(v) for v in vals)
x0, cw, ch = 55.4, 1.45, 2.8
k = 0
for gi, (gname, items) in enumerate(groups):
    for name, v in items:
        ident = name in ('Arm swing', 'Foot clearance')
        ax.add_patch(Rectangle((x0 + k * cw, Y1 + 11.8), cw - 0.12, ch, fc=cmap(abs(v) / vmax) if v != 0 else '#eeeeee',
                               ec=BLUE if ident else 'white', lw=1.7 if ident else 0.4))
        k += 1
    gx = x0 + (k - len(items)) * cw; gw = len(items) * cw - 0.12
    ax.plot([gx, gx + gw], [Y1 + 11.2, Y1 + 11.2], color=GREY, lw=0.5)
    # group labels: two tiers so that adjacent labels never touch; last group named as in the main text
    lab = {'Rhythm': ('Rhythm', 0.0, 0.0), 'Amplitude': ('Amplitude', 0.0, 0.0), 'Speed': ('Speed', 0.0, -1.5),
           'Stability': ('Stability', -0.35, 0.0), 'Symmetry': ('Symmetry\n& posture', 0.25, 0.0)}[gname]
    ax.text(gx + gw / 2 + lab[1], Y1 + 10.5 + lab[2], lab[0], ha='center', va='top', fontsize=FN - 1.2, color=GREY, linespacing=1.05)
ax.text(x0, Y1 + 16.3, 'w: 15 components (unit vector)', ha='left', va='bottom', fontsize=F, color=DARK)
ax.text(x0, Y1 + 14.9, 'blue outline: 95% CI excludes zero', ha='left', va='bottom', fontsize=FN, color=BLUE)
ax.add_patch(FancyBboxPatch((54 + 17.6, Y1 + H1 - 3.7), 5.3, 2.2, boxstyle='round,pad=0,rounding_size=0.6', fc=BLUE, ec='none'))
ax.text(54 + 20.25, Y1 + H1 - 2.6, 'FROZEN', ha='center', va='center', fontsize=FN + 0.2, color='white', fontweight='bold')
for ytxt, s in [(Y1 + 6.9, 'μ, σ and w fixed after derivation'), (Y1 + 4.7, 'No re-fitting in any later cohort'),
                (Y1 + 2.6, 'Arm swing and foot clearance are'), (Y1 + 1.3, 'the only identifiable components')]:
    ax.text(66.0, ytxt, s, ha='center', va='center', fontsize=F if ytxt > Y1 + 4 else FN + 0.3,
            color=DARK if ytxt > Y1 + 4 else GREY, style='normal' if ytxt > Y1 + 4 else 'italic')

# --- (4) evaluation: projection icon ---
ax.text(83.6, Y1 + H1 - 5.2, 'read-only projection', ha='left', va='center', fontsize=F, color=DARK)
a = inset(84.5, Y1 + 10.0, 12, 6.4, '#f1eef7')
a.spines['bottom'].set_visible(False)
a.annotate('', xy=(1.0, 0.0), xytext=(-1.0, 0.0), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.3, mutation_scale=9))
for xx, yy in [(-0.6, 0.55), (-0.2, -0.5), (0.3, 0.45), (0.55, -0.35), (0.75, 0.3)]:
    a.plot(xx, yy, 'o', ms=2.2, color=GREY); a.plot([xx, xx], [0, yy], ls=':', lw=0.6, color=BLUE_L)
    a.plot(xx, 0, 'o', ms=2.0, color=BLUE)
a.set_xlim(-1.2, 1.2); a.set_ylim(-0.8, 0.8); a.set_xticks([]); a.set_yticks([])
for ytxt, s in [(Y1 + 6.6, 'BMCLab  19 pairs'), (Y1 + 4.2, 'PD-GaM · 3DGait'), (Y1 + 1.8, 'E-LC  17 pairs (external)')]:
    ax.text(90.25, ytxt, s, ha='center', va='center', fontsize=F, color=DARK if ytxt > Y1 + 4 else GREY)

# =================== vertical connector ===================
# bus at y = 36.9; the explanatory line sits above it, clear of both side verticals
BUS = 36.9
ax.plot([16.75, 16.75], [Y1 - 0.4, BUS], color=GREY, lw=0.8, solid_capstyle='round')
ax.plot([90.25, 90.25], [Y1 - 0.4, BUS], color=GREY, lw=0.8, solid_capstyle='round')
ax.plot([16.75, 90.25], [BUS, BUS], color=GREY, lw=0.8, solid_capstyle='round')
for xc in (16.75, 50.25, 83.75):
    ax.add_patch(FancyArrowPatch((xc, BUS), (xc, 34.3), arrowstyle='-|>', mutation_scale=9, lw=0.8, color=GREY, shrinkA=0, shrinkB=0))
ax.text(53.5, 38.5, 'all windows, walks and subjects scored with the frozen μ, σ, w  →  COSMIN assessment',
        ha='center', va='center', fontsize=FN + 0.3, color=GREY, style='italic')

# =================== Row 2: COSMIN cards (y 12-34) ===================
Y2, H2 = 12.0, 22.0
CW = 32.5
cards = [(0.5, 'Reliability', 'between-segment agreement, same state', 'ICC(2,1) · SEM · MDC95', '#eaf1f8', '#7a9cc0', BLUE),
         (33.75, 'Validity', 'association with the gait rating', 'standardised β · 3 cohorts', '#f1eef7', '#a596c4', '#7d6ba3'),
         (67.0, 'Responsiveness', 'sensitivity to an OFF–ON transition', 'SRM · detection rate', '#fbeeee', '#cf9b9b', ROSE)]
for x, name, sub, metrics, fc, ec, col in cards:
    card(x, Y2, CW, H2, fc, ec)
    ax.text(x + 2.0, Y2 + H2 - 2.4, name, ha='left', va='center', fontsize=FT + 0.4, fontweight='bold', color=col)
    ax.text(x + 2.0, Y2 + H2 - 5.2, sub, ha='left', va='center', fontsize=F, color=DARK)
    ax.text(x + 2.0, Y2 + 2.0, metrics, ha='left', va='center', fontsize=F, fontweight='bold', color=col)

# reliability mini-panel: two walks per subject
a = inset(20.5, Y2 + 4.5, 11.5, 10.5, fc='#eaf1f8')
rng = np.random.default_rng(5)
for i in range(9):
    v = rng.normal(0, 1); d = rng.normal(0, 0.28)
    a.plot([0, 1], [v - d / 2, v + d / 2], color=BLUE_L, lw=0.8)
    a.plot(0, v - d / 2, 'o', ms=2.0, color=GREY); a.plot(1, v + d / 2, 'o', ms=2.0, color=BLUE)
a.set_xlim(-0.4, 1.4); a.set_ylim(-2.6, 2.6); a.set_xticks([0, 1]); a.set_xticklabels(['walk 1', 'walk 2'])
a.set_yticks([])

# validity mini-panel: score vs ordinal rating
a = inset(53.5, Y2 + 6.0, 11.5, 9.0, fc='#f1eef7')
rng = np.random.default_rng(7)
for r in range(4):
    y = 1.6 - 1.05 * r + rng.normal(0, 0.4, 10)
    a.plot(r + rng.uniform(-0.18, 0.18, 10), y, 'o', ms=1.8, color='#7d6ba3', alpha=0.9)
a.plot([-0.3, 3.3], [1.9, -1.9], color=ROSE, lw=1.0)
a.set_xlim(-0.5, 3.5); a.set_ylim(-2.8, 2.8); a.set_xticks(range(4)); a.set_xticklabels(['0', '1', '2', '3'])
a.set_yticks([])
a.set_xlabel('gait rating', fontsize=FN + 0.3, labelpad=1)

# responsiveness mini-panel: OFF -> ON with MDC band
a = inset(86.5, Y2 + 4.5, 11.5, 10.5, fc='#fbeeee')
a.spines['bottom'].set_visible(False)
a.axhspan(-0.35, 0.35, color='#f2c9c9', alpha=0.7, lw=0)
a.axhline(0, color=GREY, lw=0.6)
rng = np.random.default_rng(9)
for i in range(10):
    dlt = rng.normal(0.75, 0.6)
    a.annotate('', xy=(1, dlt), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=ROSE if abs(dlt) > 0.35 else '#d9a3a3',
                                                               lw=0.8, mutation_scale=5, shrinkA=1, shrinkB=1))
a.set_xlim(-0.4, 1.4); a.set_ylim(-1.6, 1.9); a.set_xticks([0, 1]); a.set_xticklabels(['OFF', 'ON'])
a.set_yticks([])
a.text(1.36, -0.5, '±MDC95', ha='right', va='top', fontsize=FN - 0.3, color='#8a2b2b')

# =================== Row 3: robustness chips (y 1-9) ===================
card(0.5, 1.0, 99, 8.2, '#f6f6f6', '#c4c4c4', r=0.8)
ax.add_patch(Polygon([(2.2, 7.6), (5.0, 7.6), (5.0, 4.6), (3.6, 3.2), (2.2, 4.6)], closed=True, fc=BLUE_L, ec=BLUE, lw=0.8))
ax.plot([2.8, 3.4, 4.5], [5.6, 4.5, 6.4], color=DARK, lw=1.0, solid_capstyle='round')
ax.text(6.0, 5.1, 'Robustness', ha='left', va='center', fontsize=FT, fontweight='bold', color=DARK)
chips = ['Leave-one-subject-out\ncross-fitting', 'MDC95-aligned\nthresholds', 'Window length\n1.5 / 2 / 3 s',
         'Corrected speed\nand stride CV', 'Computable\nwindows only', 'Freezers vs\nnonfreezers']
cx = 18.6
for c in chips:
    wdt = 12.6
    ax.add_patch(FancyBboxPatch((cx, 2.2), wdt, 5.6, boxstyle='round,pad=0,rounding_size=0.8', fc='white', ec='#bdbdbd', lw=0.6))
    ax.text(cx + wdt / 2, 5.0, c, ha='center', va='center', fontsize=FN + 0.3, color=DARK, linespacing=1.15)
    cx += wdt + 0.5

for out in sys.argv[1:]:
    fig.savefig(out, dpi=600 if out.endswith('.png') else None, facecolor='white')
    print('saved', out)
