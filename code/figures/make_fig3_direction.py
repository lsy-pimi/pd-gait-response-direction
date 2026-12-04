# -*- coding: utf-8 -*-
"""Fig. 3: (a) all 15 frozen weights with subject-level bootstrap 95% CI (Supplementary Table B1);
(b) within-subject ON/OFF AUC, in-sample and cross-fitted (Section 4.1)."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'svg.fonttype': 'path'})
names = ['Arm swing', 'Foot clearance', 'Mean step length', 'Trunk flexion', 'Cadence',
         'Step-length asymmetry', 'Step time', 'Mean step width', 'Stability margin (SD)',
         'Head range', 'Stability margin (min)', 'Step width (SD)', 'Step length (SD)', 'Speed', 'Stride-time CV']
w = [0.816, 0.429, 0.274, 0.158, 0.126, 0.112, 0.080, 0.077, -0.075, 0.055, -0.029, 0.005, -0.001, 0.0, 0.0]
lo = [0.512, 0.216, -0.018, -0.023, -0.140, -0.149, -0.160, -0.173, -0.365, -0.152, -0.233, -0.202, -0.011, 0.0, 0.0]
hi = [0.921, 0.642, 0.406, 0.328, 0.284, 0.252, 0.196, 0.208, 0.110, 0.218, 0.206, 0.123, 0.012, 0.0, 0.0]
ident = [True, True] + [False] * 13
dark, light, grey, teal = '#2f6da8', '#9dbfdd', '#4f4f4f', '#7fc4bd'

fig = plt.figure(figsize=(7.2, 3.4), dpi=600)
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.35, left=0.21, right=0.98, top=0.90, bottom=0.17)

ax = fig.add_subplot(gs[0])
yy = list(range(len(w)))[::-1]
for i, yv in enumerate(yy):
    ax.barh(yv, w[i], color=dark if ident[i] else light, height=0.62)
    ax.plot([lo[i], hi[i]], [yv, yv], color=grey, lw=0.9)
    ax.plot([lo[i], lo[i]], [yv - 0.15, yv + 0.15], color=grey, lw=0.9)
    ax.plot([hi[i], hi[i]], [yv - 0.15, yv + 0.15], color=grey, lw=0.9)
ax.axvline(0, color='black', lw=0.7)
ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=6.6)
ax.set_ylim(-0.9, 15.6); ax.set_xlim(-0.5, 1.05)
ax.set_xlabel('Axis weight (unit vector)', fontsize=7)
ax.tick_params(axis='x', labelsize=6.6)
ax.grid(axis='x', color='#e6e6e6'); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.set_title('(a) Frozen axis weights with 95% bootstrap CI', loc='left', fontsize=7.8, fontweight='bold', pad=6)
ax.text(0.98, 0.04, 'dark: CI excludes zero (2 of 15)\nlight: CI includes zero', transform=ax.transAxes,
        ha='right', va='bottom', fontsize=6.0, color='#333333')

ax = fig.add_subplot(gs[1])
vals = [0.739, 0.732]
cols = [dark, teal]
x = [0, 1]
ax.bar(x, vals, color=cols, width=0.58)
ax.errorbar([0], [0.739], yerr=[[0.739 - 0.625], [0.848 - 0.739]], fmt='none', ecolor='#333333', capsize=4, lw=0.9)
ax.errorbar([1], [0.732], yerr=[[0.236], [0.236]], fmt='none', ecolor='#777777', capsize=4, lw=0.9)
ax.text(0, 0.739 + 0.17, '0.739', ha='center', va='bottom', fontsize=7)
ax.text(1, 0.732 + 0.27, '0.732 ± 0.236', ha='center', va='bottom', fontsize=7)
ax.axhline(0.5, color='#888888', lw=0.8, ls=(0, (4, 2)))
ax.text(2.0, 0.515, 'chance level 0.5', ha='right', va='bottom', fontsize=6.0, color='#666666')
ax.set_xticks(x); ax.set_xticklabels(['Full axis\n(n = 19 pairs)', 'Cross-fitted\n(n = 16)'], fontsize=6.6)
ax.set_ylim(0.2, 1.02); ax.set_xlim(-0.6, 2.0)
ax.set_ylabel('Within-subject ON/OFF AUC', fontsize=7)
ax.tick_params(axis='y', labelsize=6.6)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.set_title('(b) Within-subject ON/OFF AUC', loc='left', fontsize=7.8, fontweight='bold', pad=6)
ax.text(0.02, 0.03, 'error bars: 95% CI (full axis), SD (cross-fitted)', transform=ax.transAxes,
        fontsize=5.8, color='#555555')

for out in sys.argv[1:]:
    fig.savefig(out, dpi=600 if out.endswith('.png') else None, facecolor='white')
    print('saved', out)
