# -*- coding: utf-8 -*-
"""Fig. 4-7 (manuscript-20), restyled to match Fig. 3. All numbers are read from code/carepd/results/*.json;
the Bland-Altman pairs are recomputed from the raw BMCLab features with the same seed as the original script.
Run with the Anaconda interpreter (needs scipy for p5_treatment_axis).  Usage: python make_fig4_7.py .png .svg .pdf"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
RES = os.path.join(ROOT, 'code', 'carepd', 'results')
sys.path.insert(0, os.path.join(ROOT, 'code', 'carepd'))

STYLE = {'font.family': 'Arial', 'font.size': 7, 'svg.fonttype': 'path', 'axes.unicode_minus': True}
dark, light, teal, grey = '#2f6da8', '#9dbfdd', '#7fc4bd', '#4f4f4f'
warm, red, grid = '#d9822b', '#c0392b', '#e6e6e6'
MINUS = lambda s: s.replace('-', '−')
M = lambda v: MINUS(f'{v:+.3f}')

MET = json.load(open(os.path.join(RES, 'metrology.json'), encoding='utf-8'))
ANC = json.load(open(os.path.join(RES, 'anchor.json'), encoding='utf-8'))['primary']
LOSO = json.load(open(os.path.join(RES, 'loso_cosines.json'), encoding='utf-8'))
SUP = json.load(open(os.path.join(RES, 'revision9_supplement.json'), encoding='utf-8'))
MEX = json.load(open(os.path.join(RES, 'metrology_extra.json'), encoding='utf-8'))
GPN = json.load(open(os.path.join(RES, 'gp_figure_numbers.json'), encoding='utf-8'))


def style():
    """Applied after the data modules are imported (they overwrite rcParams)."""
    plt.rcParams.update(STYLE)


def clean(ax, title, fs=7.4):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=grid); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', fontsize=fs, fontweight='bold', pad=6)
    ax.tick_params(labelsize=6.6)


def forest(ax, axt, labels, beta, lo, hi, pooled_last=False, xlabel=''):
    n = len(beta); ys = list(range(n))[::-1]
    axt.text(0.0, n - 0.42, 'β [95% CI]', fontsize=6.0, color=grey, va='center')
    for i, y in enumerate(ys):
        is_pool = pooled_last and i == n - 1
        c = warm if is_pool else dark
        if is_pool:
            ax.add_patch(Polygon([[lo[i], y], [beta[i], y + 0.22], [hi[i], y], [beta[i], y - 0.22]], closed=True, fc=c, ec=c))
        else:
            ax.plot([lo[i], hi[i]], [y, y], color=c, lw=1.0)
            for xx in (lo[i], hi[i]):
                ax.plot([xx, xx], [y - 0.13, y + 0.13], color=c, lw=1.0)
            ax.plot([beta[i]], [y], marker='s', ms=4.2, color=c)
        axt.text(0.0, y, f'{M(beta[i])} [{M(lo[i])}, {M(hi[i])}]', fontsize=5.9, color=c, va='center')
    ax.axvline(0, color='#888888', lw=0.8, ls=(0, (4, 2)))
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=6.4)
    ax.set_ylim(-0.7, n - 0.3)
    ax.grid(axis='y', visible=False); ax.grid(axis='x', color=grid); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='x', labelsize=6.6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7)
    axt.set_xlim(0, 1); axt.set_ylim(ax.get_ylim()); axt.axis('off')


# ------------------------------------------------------------------ Fig. 4 reliability
def fig4(within_m, within_d):
    fig = plt.figure(figsize=(7.2, 2.6), dpi=600)
    gs = fig.add_gridspec(1, 3, wspace=0.40, left=0.075, right=0.985, top=0.89, bottom=0.12)
    ON, OFF = MET['within_state']['ON'], MET['within_state']['OFF']
    BA = MET['bland_altman']['within_state']
    assert abs(within_d.mean() - BA['bias']) < 1e-6 and len(within_d) == BA['n']

    ax = fig.add_subplot(gs[0])
    icc21 = [ON['icc21'], OFF['icc21']]
    ax.errorbar([-0.12, 0.88], [c['icc_median'] for c in icc21],
                yerr=[[c['icc_median'] - c['lo'] for c in icc21], [c['hi'] - c['icc_median'] for c in icc21]],
                fmt='o', ms=4.5, color=dark, ecolor=dark, capsize=3, lw=1.0, label='ICC(2,1), median [2.5–97.5 pct.]')
    ax.plot([0.12, 1.12], [ON['icc11'], OFF['icc11']], marker='D', ms=4, color=warm, ls='none', label='ICC(1,1)')
    for xx, c in zip([-0.12, 0.88], icc21):
        ax.text(xx, c['hi'] + 0.006, f"{c['icc_median']:.3f}", ha='center', va='bottom', fontsize=6.3, color=dark)
    for xx, v in zip([0.12, 1.12], [ON['icc11'], OFF['icc11']]):
        ax.text(xx, v - 0.009, f'{v:.3f}', ha='center', va='top', fontsize=6.3, color=warm)
    for yv in (0.70, 0.90):
        ax.axhline(yv, color='#888888', lw=0.8, ls=(0, (4, 2)), label='Criteria 0.70 (group) / 0.90 (individual)' if yv == 0.70 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['ON', 'OFF']); ax.set_xlim(-0.5, 1.45); ax.set_ylim(0.63, 0.955)
    ax.set_ylabel('ICC between segments')
    clean(ax, '(a) Between-segment agreement')
    h, l = ax.get_legend_handles_labels()
    order = [l.index('ICC(2,1), median [2.5–97.5 pct.]'), l.index('ICC(1,1)'), l.index('Criteria 0.70 (group) / 0.90 (individual)')]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc='lower left', fontsize=5.6, frameon=False, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)

    ax = fig.add_subplot(gs[1])
    vals = [[ON['sem'], OFF['sem']], [ON['mdc95_walk'], OFF['mdc95_walk']], [ON['mdc95_subject'], OFF['mdc95_subject']]]
    cols = [light, dark, teal]; labs = ['SEM', 'MDC95 (segment)', 'MDC95 (subject mean)']; dx = [-0.26, 0, 0.26]
    for v, c, l, d in zip(vals, cols, labs, dx):
        b = ax.bar([0 + d, 1 + d], v, 0.24, color=c, label=l)
        for bb, vv in zip(b, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.02, f'{vv:.3f}', ha='center', va='bottom', fontsize=6.1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['ON', 'OFF']); ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, 1.80)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_ylabel('z units')
    clean(ax, '(b) Measurement error')
    ax.legend(loc='upper left', ncol=1, fontsize=6.0, frameon=False, handlelength=1.2, borderaxespad=0.1, labelspacing=0.3)

    ax = fig.add_subplot(gs[2])
    ax.scatter(within_m, within_d, s=11, color=dark, alpha=0.65, edgecolor='none')
    ax.axhline(BA['bias'], color=grey, lw=1.0)
    for yv in (BA['loa_lo'], BA['loa_hi']):
        ax.axhline(yv, color=red, lw=0.9, ls=(0, (4, 2)))
    ax.text(within_m.max(), BA['bias'] + 0.06, MINUS(f"bias {BA['bias']:+.3f}"), ha='right', va='bottom', fontsize=6.0, color=grey)
    ax.text(within_m.min(), BA['loa_hi'] - 0.06, MINUS(f"95% LoA [{BA['loa_lo']:+.2f}, {BA['loa_hi']:+.2f}]"), ha='left', va='top', fontsize=6.0, color=red)
    ax.set_xlabel('Mean of two segments (z)'); ax.set_ylabel('Difference between two segments (z)')
    clean(ax, f"(c) Bland–Altman (n = {BA['n']})")
    return fig


# ------------------------------------------------------------------ Fig. 5 validity
def fig5():
    fig = plt.figure(figsize=(7.2, 2.7), dpi=600)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 0.85, 1.0], wspace=0.55, left=0.125, right=0.985, top=0.89, bottom=0.14)
    gs0 = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.04)
    cohorts = ['BMCLab', 'PD-GaM', '3DGait']
    beta = [ANC['per_cohort'][c]['beta'] for c in cohorts] + [ANC['pooled']['beta']]
    lo = [ANC['per_cohort'][c]['beta'] - 1.96 * ANC['per_cohort'][c]['se'] for c in cohorts] + [ANC['pooled']['lo']]
    hi = [ANC['per_cohort'][c]['beta'] + 1.96 * ANC['per_cohort'][c]['se'] for c in cohorts] + [ANC['pooled']['hi']]
    labs = [f"{c}\n(n = {ANC['per_cohort'][c]['n']})" for c in cohorts] + ['Pooled\n(random effects)']
    ax = fig.add_subplot(gs0[0]); axt = fig.add_subplot(gs0[1])
    forest(ax, axt, labs, beta, lo, hi, pooled_last=True, xlabel='Standardised β')
    ax.set_xlim(-1.08, -0.25); ax.set_xticks([-1.0, -0.75, -0.5])
    ax.set_title(f"(a) Anchoring (I² = {ANC['pooled']['I2']:.0f}%)", loc='left', fontsize=7.4, fontweight='bold', pad=6)

    ax = fig.add_subplot(gs[1])
    vals = np.array([r['cosine'] for r in LOSO['values']])
    ax.hist(vals, bins=np.linspace(0.98, 1.0, 9), color=teal, edgecolor='white', lw=0.6)
    ax.axvline(LOSO['mean'], color=dark, lw=1.2)
    ax.text(LOSO['mean'] - 0.002, 6.5, f"mean {LOSO['mean']:.3f}\nmin {LOSO['min']:.3f}", ha='right', va='top', fontsize=6.0, color=dark)
    ax.set_xlim(0.98, 1.0); ax.set_xticks([0.98, 0.99, 1.0]); ax.set_xticklabels(['0.98', '0.99', '1.00'])
    ax.set_ylim(0, 6.8); ax.set_yticks(range(0, 7, 2))
    ax.set_xlabel('Cosine similarity to the full axis'); ax.set_ylabel('Subjects')
    clean(ax, f"(b) Leave-one-subject-out\naxis stability (n = {len(vals)})")

    ax = fig.add_subplot(gs[2])
    e, b = GPN['fig4']['elc_srm'], GPN['fig4']['bmc_srm_ci']; sb = MEX['srm_bootstrap']
    for xx, m, l, h, c in ((0, e, b[0], b[1], dark), (1, sb['srm_dir'], sb['srm_dir_lo'], sb['srm_dir_hi'], warm)):
        ax.errorbar([xx], [m], yerr=[[m - l], [h - m]], fmt='o', ms=5, color=c, ecolor='#333333', capsize=3, lw=1.0)
        ax.text(xx, h + 0.08, f"{m:.3f}\n[{l:.3f}, {h:.3f}]", ha='center', va='bottom', fontsize=6.0, color=c)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['E-LC\nexternal\n17 pairs', 'BMCLab\ninternal\n19 pairs'])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 2.7); ax.set_ylabel('SRM')
    clean(ax, '(c) ON/OFF SRM (95% CI)')
    return fig


# ------------------------------------------------------------------ Fig. 6 responsiveness
def fig6():
    fig = plt.figure(figsize=(7.2, 2.6), dpi=600)
    gs = fig.add_gridspec(1, 3, wspace=0.40, left=0.075, right=0.985, top=0.89, bottom=0.14)
    f5, sb, rp = GPN['fig5'], MEX['srm_bootstrap'], MET['responsiveness']
    ax = fig.add_subplot(gs[0])
    ax.plot(f5['thresholds'], f5['axis_det'], 'o-', color=dark, lw=1.2, ms=4.5, label='Candidate direction')
    ax.axhline(f5['updrs_det'], color=warm, lw=1.1, ls=(0, (4, 2)), label='UPDRS gait item')
    ax.text(1.02, f5['updrs_det'] + 2.5, f"{f5['updrs_det']:.1f}%", ha='right', va='bottom', fontsize=6.2, color=warm)
    ax.text(0.0, f5['axis_det'][0] + 3.0, f"{f5['axis_det'][0]:.1f}%", ha='left', va='bottom', fontsize=6.2, color=dark)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlim(-0.05, 1.05); ax.set_ylim(0, 100)
    ax.set_xlabel('Detection threshold (Δ > t, z units)'); ax.set_ylabel('Subjects with detected improvement (%)')
    clean(ax, '(a) Detection vs threshold')
    ax.legend(loc='lower left', fontsize=6.0, frameon=False)

    ax = fig.add_subplot(gs[1])
    for xx, m, l, h, c in ((0, sb['srm_dir'], sb['srm_dir_lo'], sb['srm_dir_hi'], dark), (1, sb['srm_up'], sb['srm_up_lo'], sb['srm_up_hi'], warm)):
        ax.errorbar([xx], [m], yerr=[[m - l], [h - m]], fmt='o', ms=5, color=c, ecolor='#333333', capsize=3, lw=1.0)
        ax.text(xx, h + 0.06, f"{m:.3f}\n[{l:.3f}, {h:.3f}]", ha='center', va='bottom', fontsize=6.0, color=c)
    ax.text(0.03, 0.97, f"ratio {sb['ratio']:.2f}\n[{sb['ratio_lo']:.2f}, {sb['ratio_hi']:.2f}]", transform=ax.transAxes, ha='left', va='top', fontsize=5.8, color='#666666')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Candidate\ndirection', 'UPDRS\ngait item']); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 1.75)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_ylabel('SRM')
    clean(ax, '(b) SRM (95% CI)')

    ax = fig.add_subplot(gs[2])
    dv = np.arange(-2, 2); cnt = f5['du_counts']
    ax.bar(dv, cnt, color=[red if v == 0 else light for v in dv], width=0.62)
    for v, c in zip(dv, cnt):
        ax.text(v, c + 0.25, str(c), ha='center', va='bottom', fontsize=6.6)
    ax.text(0.5, 0.95, f"{rp['updrs']['n_unchanged']}/19 (57.9%) unchanged", transform=ax.transAxes, ha='center', va='top', fontsize=6.3, color=red)
    ax.set_xticks(dv); ax.set_xticklabels(['−2', '−1', '0', '+1']); ax.set_ylim(0, 13.5); ax.set_yticks(range(0, 13, 3))
    ax.set_xlabel('ΔUPDRS gait item (ON − OFF, points)'); ax.set_ylabel('Subjects')
    clean(ax, '(c) Rating change')
    return fig


# ------------------------------------------------------------------ Fig. 7 supplementary analyses
def fig7(FEAT_NAMES):
    fig = plt.figure(figsize=(7.2, 2.75), dpi=600)
    # absolute layout in inches (figure 7.2 x 2.75 in): [x0, width] per panel; gaps hold the long tick labels
    W, H = 7.2, 2.75; y0, hh = 0.52, 1.84
    box = lambda x0, w: [x0 / W, y0 / H, w / W, hh / H]
    ax = fig.add_axes(box(0.58, 1.02))
    tags = ['BMCLab', 'BMCLab_win45', 'BMCLab_win60', 'BMCLab_win90']; xs = [0, 1, 2, 3]
    auc = [SUP['window_length'][t]['paired']['auc_mean'] for t in tags]; sd = [SUP['window_length'][t]['paired']['auc_sd'] for t in tags]
    nn = [SUP['window_length'][t]['paired']['n'] for t in tags]
    cos = [SUP['window_length'][t]['cos_with_1s'] for t in tags]
    ax.errorbar(xs, auc, yerr=sd, fmt='o-', color=dark, capsize=3, lw=1.1, ms=4.5, label='Within-subject AUC (mean ± SD)')
    ax.axhline(0.5, color='#888888', lw=0.8, ls=':')
    ax.text(-0.42, 0.485, 'chance level', ha='left', va='top', fontsize=5.6, color='#666666')
    for x_, a_, s_ in zip(xs, auc, sd):
        ax.text(x_ - 0.10, a_ + s_, f'{a_:.3f}', ha='right', va='center', fontsize=6.0, color=dark)
    ax.set_xticks(xs); ax.set_xticklabels(['1', '1.5', '2', '3']); ax.set_xlim(-0.45, 3.95); ax.set_ylim(0.2, 1.25)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('Window length (s)'); ax.set_ylabel('Within-subject AUC', color=dark)
    ax2 = ax.twinx()
    xc = [x_ + 0.18 for x_ in xs]  # cosine series dodged to the right of the AUC error bars
    ax2.plot(xc, cos, 's--', color=teal, lw=1.1, ms=4.5)
    ax2.set_ylim(0.845, 1.025); ax2.set_yticks([0.85, 0.90, 0.95, 1.0]); ax2.grid(False)
    ax2.tick_params(labelsize=6.6, colors=teal); ax2.spines['top'].set_visible(False); ax2.spines['right'].set_color(teal)
    ax2.annotate('Cosine to the 1 s axis', xy=(1.0, 1.0), xycoords='axes fraction', xytext=(5, 2), textcoords='offset points', ha='left', va='bottom', fontsize=5.6, color=teal)
    for x_, c_ in zip(xc, cos):
        ax2.annotate(f'{c_:.3f}', xy=(x_, c_), xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=6.0, color=teal)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=grid); ax.set_axisbelow(True); ax.tick_params(labelsize=6.6)
    ax.set_title('(a) Window length', loc='left', fontsize=7.4, fontweight='bold', pad=6)

    ax = fig.add_axes(box(3.02, 1.05))
    wo = np.array(MET['axis']['w']); wc = np.array([SUP['corrected']['axis']['weights'][f] for f in FEAT_NAMES])
    keep = [i for i in range(len(FEAT_NAMES)) if abs(wo[i]) >= 0.1 or abs(wc[i]) >= 0.1]
    keep = sorted(keep, key=lambda i: (-abs(wo[i]), -abs(wc[i])))
    CN = {'arm_swing': 'Arm swing', 'foot_lift': 'Foot clearance', 'step_len_mean': 'Mean step length', 'stoop': 'Trunk flexion',
          'cadence': 'Cadence', 'step_asym': 'Step-length asymmetry', 'speed': 'Gait speed'}
    ys = list(range(len(keep)))[::-1]
    for i, y in zip(keep, ys):
        ax.plot([wo[i], wc[i]], [y, y], color='#bbbbbb', lw=1.0, zorder=1)
        ax.plot([wo[i]], [y], 'o', ms=4.5, color=dark, zorder=3)
        ax.plot([wc[i]], [y], 's', ms=4.2, color=warm, zorder=3)
        ax.text(max(wo[i], wc[i]) + 0.035, y, f'{wo[i]:.3f} → {wc[i]:.3f}', va='center', fontsize=5.8, color=grey)
    ax.set_yticks(ys); ax.set_yticklabels([CN[FEAT_NAMES[i]] for i in keep], fontsize=6.4)
    ax.set_ylim(-0.7, len(keep) - 0.3); ax.set_xlim(-0.05, 1.12); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel('Axis weight')
    clean(ax, '(b) Original vs corrected axis')
    ax.grid(axis='y', visible=False); ax.grid(axis='x', color=grid)
    ax.plot([], [], 'o', ms=4.5, color=dark, ls='none', label='Original'); ax.plot([], [], 's', ms=4.2, color=warm, ls='none', label='Corrected')
    ax.legend(loc='upper left', fontsize=5.6, frameon=False, handlelength=1.0, title=f"cosine {SUP['corrected']['axis']['cos_with_original']:.3f}", title_fontsize=5.6, borderaxespad=0.2, labelspacing=0.3)

    aS = {k: v['rows'][0] for k, v in SUP['anchor_state'].items() if v['rows']}
    keys = ['all', 'on', 'off', 'subject_state']
    beta = [aS[k]['beta'] for k in keys]; se = [aS[k]['se'] for k in keys]
    labs = ['All states (primary)\nn = 23 subjects', 'ON only\nn = 22 subjects', 'OFF only\nn = 20 subjects', 'Subject–state\nn = 42 observations']
    ax = fig.add_axes(box(5.17, 0.74)); axt = fig.add_axes(box(5.95, 1.22))
    forest(ax, axt, labs, beta, [b - 1.96 * s for b, s in zip(beta, se)], [b + 1.96 * s for b, s in zip(beta, se)], xlabel='Standardised β (BMCLab)')
    ax.set_xlim(-1.12, 0.0); ax.set_xticks([-1.0, -0.5, 0.0])
    ax.set_title('(c) Anchoring by medication state', loc='left', fontsize=7.4, fontweight='bold', pad=6)
    return fig


if __name__ == '__main__':
    from p5_treatment_axis import load, FEAT_NAMES, derive_axis
    style()
    mu, sigma, w, _ = derive_axis()
    d = load('BMCLab'); sc = ((d['feat'] - mu) / sigma) @ w
    subj, med, walk = d['subject'], d['medication'], d['walk']
    seg = {}
    for s in np.unique(subj):
        for st in (0, 1):
            idx = np.where((subj == s) & (med == st))[0]
            if len(idx) == 0:
                continue
            seg[(s, st)] = np.array([sc[idx][walk[idx] == k].mean() for k in np.unique(walk[idx])])
    rng = np.random.default_rng(0); wm, wd = [], []
    for (s, st), v in seg.items():
        if len(v) >= 2:
            a, b = rng.choice(len(v), 2, replace=False)
            wm.append((v[a] + v[b]) / 2); wd.append(v[a] - v[b])
    figs = {'fig4_reliability': fig4(np.array(wm), np.array(wd)), 'fig5_validity': fig5(), 'fig6_responsiveness': fig6(), 'fig7_supplement': fig7(FEAT_NAMES)}
    for name, fig in figs.items():
        for ext in sys.argv[1:]:
            out = os.path.join(ROOT, name + ext)
            fig.savefig(out, dpi=600 if ext == '.png' else None, facecolor='white')
        plt.close(fig); print('saved', name, sys.argv[1:])
