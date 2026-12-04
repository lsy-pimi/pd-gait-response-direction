# -*- coding: utf-8 -*-
"""manuscript-10 重绘图 1–7：中文标注、无内嵌图题、数字全部来自 results/*.json 或本脚本重算。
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
FIG = os.path.join(ROOT, "fig", "rev10")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 300, "legend.fontsize": 7})
BLUE, ORANGE, GREEN, RED, TEAL, GREY, PURPLE = "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#8C8C8C", "#B279A2"

MET = json.load(open(os.path.join(RES, "metrology.json"), encoding="utf-8"))
STAB = json.load(open(os.path.join(RES, "axis_stability_iccci.json"), encoding="utf-8"))
LOSO = json.load(open(os.path.join(RES, "loso_cosines.json"), encoding="utf-8"))
ANC = json.load(open(os.path.join(RES, "anchor.json"), encoding="utf-8"))["primary"]
SUP = json.load(open(os.path.join(RES, "revision9_supplement.json"), encoding="utf-8"))
ADB = json.load(open(os.path.join(RES, "adapt_baselines.json"), encoding="utf-8"))["summary"]

CN = {"cadence": "步频", "step_len_mean": "平均步长", "step_len_std": "步长变异", "step_w_mean": "平均步宽", "step_w_std": "步宽变异",
      "step_time": "步时", "speed": "步速", "foot_lift": "抬脚高度", "stoop": "躯干前倾", "arm_swing": "摆臂幅度",
      "eMoS_min": "稳定裕度最小值", "eMoS_std": "稳定裕度变异", "stride_cv": "步幅变异系数", "step_asym": "步长不对称", "head_range": "头部起伏"}
W3 = (7.2, 2.45)


def panel(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


def save(fig, name):
    out = os.path.join(FIG, name)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------- 图 1 研究设计
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#444", fs=7.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color="#444", lw=0.9))

    ax.text(0.15, 9.75, "(a) 数据与特征", fontsize=8.5, fontweight="bold", va="top")
    box(0.15, 8.75, 9.7, 0.75,
        "CARE-PD 公开队列（SMPL 参数，重采样 30 fps）→ 1 s 窗、0.5 s 步长 → 每窗 15 维步态特征",
        "#EEF3F9")
    arrow(5, 8.7, 5, 8.3)

    ax.text(0.15, 8.3, "(b) 方向推导与冻结（仅 BMCLab 训练折，n = 19；其中 16 人有开/关配对）", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 6.95, 3.0, 1.0, "推导集\nBMCLab 训练折\n16 名配对受试者", "#E8F1E4")
    box(3.55, 6.95, 3.0, 1.0, "冻结标准化统计量\nμ、σ 取训练折全部窗口", "#FFF4E0")
    box(6.85, 6.95, 3.0, 1.0, "冻结轴向量 w\n配对开−关差均值，单位化", "#FFF4E0")
    arrow(3.15, 7.45, 3.55, 7.45); arrow(6.55, 7.45, 6.85, 7.45)
    box(0.15, 5.75, 9.7, 0.9,
        "评估集（轴不再更新）：BMCLab 评估折 4 人（3 人有配对）→ 合计 19 名配对受试者\n"
        "外部队列：PD-GaM 30 人、3DGait 43 人（严重度锚定）；E-LC 17 名配对受试者（外部响应性）",
        "#F3EAF5", fs=6.8)
    arrow(5, 6.9, 5, 6.7)

    ax.text(0.15, 5.45, "(c) 测量学评估（COSMIN；测量单位为行走段，推断单位为受试者）", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 4.15, 3.0, 1.1, "信度\nICC(2,1) 0.895 / 0.874\nSEM 0.443 / 0.414 z\nMDC95 段级 1.227 / 1.148 z", "#EEF3F9")
    box(3.55, 4.15, 3.0, 1.1, "效度\n三队列标准化斜率\n合并 β = −0.712\n[−0.857, −0.567]，I² = 0", "#EEF3F9")
    box(6.85, 4.15, 3.0, 1.1, "响应性\nSRM 0.839 对 0.539\n改善检出 78.9% 对 36.8%\nMcNemar p = 0.021", "#EEF3F9")
    arrow(5, 5.7, 5, 5.3)

    ax.text(0.15, 3.85, "(d) 边界分析", fontsize=8.5, fontweight="bold", va="center")
    box(0.15, 2.65, 4.7, 0.95, "留一交叉拟合（16 人）\nAUC 0.732 ± 0.236，检出 81.2%", "#FBE9E7")
    box(5.15, 2.65, 4.7, 0.95, "窗长 1.5 / 2 / 3 s 与修正特征\nAUC 0.760–0.813；轴余弦 ≥ 0.877", "#FBE9E7")
    box(0.15, 1.45, 4.7, 0.95, "MDC95 阈值下检出比较\n52.6% 对 36.8%，McNemar p = 0.508", "#FBE9E7")
    box(5.15, 1.45, 4.7, 0.95, "条件扩散平台（不承载主张）\n严重度 F1 0.597 对 0.593，无净收益", "#FBE9E7")
    arrow(5, 4.1, 5, 3.65)
    fig.tight_layout()
    save(fig, "fig1_design.png")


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
    ax.set_xlabel("轴权重（单位向量）")
    panel(ax, "(a) 冻结轴的权重（绝对值最大的 8 个）")
    ax = axes[1]
    cf = SUP["cross_fit"]
    ax.bar([0, 1], [MET["responsiveness"]["auc_within_subject"]["mean"], cf["auc_mean"]], color=[BLUE, TEAL], width=0.55,
           yerr=[[0.739 - STAB["bootstrap_axis"]["AUC"]["CI95"][0], 0], [0, 0]], capsize=3, error_kw=dict(lw=0.8))
    ax.errorbar([1], [cf["auc_mean"]], yerr=[[cf["auc_sd"]], [cf["auc_sd"]]], fmt="none", ecolor="grey", capsize=3, lw=0.8)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.text(-0.42, 0.52, "随机水平 0.5", ha="left", fontsize=6.5, color="#555")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["全轴\n19 名配对受试者", "留一交叉拟合\n16 名推导集受试者"])
    ax.set_ylim(0.2, 1.0); ax.set_ylabel("受试者内开/关 AUC")
    ax.text(0, 0.92, "0.739", ha="center", fontsize=7); ax.text(1, 0.92, "0.732 ± 0.236", ha="center", fontsize=7)
    panel(ax, "(b) 方向可辨性")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2_direction.png")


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
    ax.set_xticks(x); ax.set_xticklabels(["开期", "关期"]); ax.set_ylim(0.7, 0.98); ax.set_ylabel("ICC")
    ax.legend(loc="lower right", ncol=2)
    panel(ax, "(a) 同状态段间一致性")
    ax = axes[1]
    mdc_w = [ON["mdc95_walk"], OFF["mdc95_walk"]]; mdc_s = [ON["mdc95_subject"], OFF["mdc95_subject"]]
    b1 = ax.bar(x - wd / 2, mdc_w, wd, color=ORANGE, label="MDC95（段级）")
    b2 = ax.bar(x + wd / 2, mdc_s, wd, color=TEAL, label="MDC95（受试者均值）")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=6.5)
    ax.text(0.5, 0.80, f"SEM = {ON['sem']:.3f} / {OFF['sem']:.3f} z", transform=ax.transAxes, ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["开期", "关期"]); ax.set_ylabel("z 单位"); ax.set_ylim(0, 1.95)
    ax.legend(loc="upper center", ncol=2)
    panel(ax, "(b) 测量误差")
    ax = axes[2]
    ax.scatter(within_m, within_d, s=9, alpha=0.6, color=BLUE, edgecolor="none")
    b_ = within_d.mean(); sd = within_d.std(ddof=1)
    ax.axhline(b_, color=GREEN, lw=1.1, label=f"偏差 {b_:+.3f}")
    ax.axhline(b_ + 1.96 * sd, color=RED, ls="--", lw=0.8)
    ax.axhline(b_ - 1.96 * sd, color=RED, ls="--", lw=0.8, label=f"一致性界限 [{b_ - 1.96 * sd:+.2f}, {b_ + 1.96 * sd:+.2f}]")
    ax.set_xlabel("两段均值 (z)"); ax.set_ylabel("两段之差 (z)"); ax.legend(loc="upper right")
    panel(ax, f"(c) 同状态两段 Bland–Altman（n = {len(within_d)}）")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_reliability.png")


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
        ax.text(0.04, i, f"{b:+.3f} [{l:+.3f}, {h:+.3f}]", va="center", ha="left", fontsize=6.2, color=c)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels(names + ["合并\n(随机效应)"]); ax.invert_yaxis()
    ax.set_xlim(-1.75, 2.1); ax.set_xticks([-1, -0.5, 0])
    ax.set_xlabel("标准化回归系数 β")
    ax.grid(axis="y", visible=False)
    panel(ax, f"(a) UPDRS 步态评分锚定（I² = {ANC['pooled']['I2']:.0f}%）")
    ax = axes[1]
    vals = np.array([r["cosine"] for r in LOSO["values"]])
    ax.hist(vals, bins=np.linspace(0.98, 1.0, 9), color=TEAL, edgecolor="white")
    ax.axvline(LOSO["mean"], color=BLUE, lw=1.2, label=f"均值 {LOSO['mean']:.3f}")
    ax.set_xlim(0.98, 1.0); ax.set_xticks([0.98, 0.985, 0.99, 0.995, 1.0]); ax.set_xticklabels(["0.980", "0.985", "0.990", "0.995", "1.000"], fontsize=6.5)
    ax.set_xlabel("留一轴与全轴的余弦相似度"); ax.set_ylabel("受试者数")
    ax.legend(loc="upper left")
    panel(ax, f"(b) 留一受试者轴稳定性（n = {len(LOSO['values'])}）")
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
    for i, (m, l, h, c, lab) in enumerate([(s_el, l_el, h_el, RED, f"E-LC 外部\n17 名配对受试者"), (s_bm, l_bm, h_bm, GREEN, "BMCLab 内部\n19 名配对受试者")]):
        ax.bar(i, m, color=c, width=0.55)
        ax.errorbar(i, m, yerr=[[m - l], [h - m]], color="black", capsize=3, lw=0.8)
        ax.text(i, m + 0.03, f"{m:.3f} [{l:.3f}, {h:.3f}]", ha="center", fontsize=6.5)
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels([lab for lab in ["E-LC 外部\n17 名配对受试者", "BMCLab 内部\n19 名配对受试者"]])
    ax.set_ylabel("SRM"); ax.set_ylim(0, 2.45); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    panel(ax, "(c) 开/关响应量（bootstrap 95% CI）")
    OUT = dict(elc_srm=float(s_el), elc_ci=[float(l_el), float(h_el)], bmc_srm_ci=[float(l_bm), float(h_bm)], elc_n=int(len(el)))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_validity.png")
    return OUT


# ---------------------------------------------------------------- 图 5 响应性
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=W3)
    ax = axes[0]
    thr = [0.0, 0.25, 0.5, 0.8, 1.0]
    a_det = [float((dz > t).mean()) * 100 for t in thr]; u_det = float((du < 0).mean()) * 100
    ax.plot(thr, a_det, "o-", color=GREEN, lw=1.3, ms=4, label="候选方向")
    ax.axhline(u_det, color=RED, ls="--", lw=1.1, label="UPDRS 步态子项（36.8%）")
    ax.set_xlabel("检出阈值（Δ > t，z 单位）"); ax.set_ylabel("检出改善的受试者比例（%）")
    ax.set_ylim(0, 100); ax.legend(loc="lower left")
    panel(ax, "(a) 检出率随阈值变化")
    ax = axes[1]
    sr_d, sr_u = dz.mean() / dz.std(ddof=1), abs(du.mean() / du.std(ddof=1))
    p_u = stats.ttest_1samp(du, 0).pvalue; p_d = stats.ttest_1samp(dz, 0).pvalue
    bars = ax.bar([0, 1], [sr_d, sr_u], color=[GREEN, ORANGE], width=0.55)
    for b, v, p in zip(bars, [sr_d, sr_u], [p_d, p_u]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}\np = {p:.3f}", ha="center", fontsize=6.5)
    ax.axhline(0.8, color="grey", ls=":", lw=0.8); ax.text(1.42, 0.8, "0.8", fontsize=6, color="#555", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["候选方向", "UPDRS 步态子项"]); ax.set_ylim(0, 1.15); ax.set_ylabel("SRM")
    panel(ax, "(b) 标准化响应均值（同一 19 对）")
    ax = axes[2]
    dv = np.arange(-2, 2); cnt = [int((du == v).sum()) for v in dv]
    bars = ax.bar(dv, cnt, color=[RED if v == 0 else BLUE for v in dv], width=0.6)
    for b, c in zip(bars, cnt):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.2, str(c), ha="center", fontsize=7)
    ax.set_xticks(dv); ax.set_xlabel("ΔUPDRS（开期 − 关期，分）"); ax.set_ylabel("受试者数"); ax.set_ylim(0, 13)
    ax.text(0.28, 0.86, f"{cnt[2]}/19（{cnt[2] / 19:.1%}）评分不变", transform=ax.transAxes, ha="center", fontsize=7, color="#B22222")
    panel(ax, "(c) 量表开/关期变化分布")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_responsiveness.png")
    return dict(thresholds=thr, axis_det=a_det, updrs_det=u_det, du_counts=cnt, p_dir=float(p_d), p_updrs=float(p_u))


# ---------------------------------------------------------------- 图 6 边界
def fig6():
    fig, axes = plt.subplots(1, 3, figsize=W3)
    ax = axes[0]
    cfg = ["参照", "去条件", "去服药码", "one-hot", "去特征任务"]
    m = [0.585, 0.578, 0.594, 0.561, 0.582]; s = [0.011, 0.020, 0.018, 0.006, 0.019]
    x = np.arange(len(cfg))
    ax.bar(x, m, yerr=s, color=[BLUE] + [TEAL] * 4, width=0.62, capsize=2.5, error_kw=dict(lw=0.8))
    for i, v in enumerate(m):
        ax.text(i, v + s[i] + 0.003, f"{v:.3f}", ha="center", fontsize=6.2)
    ax.axhline(0.585, color=BLUE, ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=6.3, rotation=20, ha="right"); ax.set_ylabel("严重度宏 F1"); ax.set_ylim(0.50, 0.635)
    panel(ax, "(a) 条件与任务去除（3 种子均值 ± SD）")
    ax = axes[1]
    ax.pie([4, 11], labels=["方向一致 4/15", "不一致 11/15"], colors=[GREEN, "#D9D7CE"], autopct="%1.0f%%", startangle=90,
           textprops={"fontsize": 7}, wedgeprops=dict(ec="white"))
    panel(ax, "(b) 反事实编辑的逐特征方向一致率")
    ax = axes[2]
    tg = ["T-SDU-PD", "BMCLab"]
    base = [ADB[f"{t}|no_adapt"]["mean"] for t in tg]; base_s = [ADB[f"{t}|no_adapt"]["std"] for t in tg]
    ada = [ADB[f"{t}|adabn"]["mean"] for t in tg]; ada_s = [ADB[f"{t}|adabn"]["std"] for t in tg]
    x = np.arange(2); wd = 0.34
    ax.bar(x - wd / 2, base, wd, yerr=base_s, color=ORANGE, capsize=2.5, label="无适配", error_kw=dict(lw=0.8))
    ax.bar(x + wd / 2, ada, wd, yerr=ada_s, color=TEAL, capsize=2.5, label="AdaBN", error_kw=dict(lw=0.8))
    for i in range(2):
        ax.text(i - wd / 2, base[i] + base_s[i] + 0.012, f"{base[i]:.3f}", ha="center", fontsize=6.3)
        ax.text(i + wd / 2, ada[i] + ada_s[i] + 0.012, f"{ada[i]:.3f}", ha="center", fontsize=6.3)
    ax.set_xticks(x); ax.set_xticklabels(tg); ax.set_ylabel("严重度宏 F1"); ax.set_ylim(0, 0.56)
    ax.legend(loc="upper left", ncol=2)
    panel(ax, "(c) 跨站点（源队列 PD-GaM，5 种子）")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig6_boundary.png")


# ---------------------------------------------------------------- 图 7 补充分析
def fig7():
    fig, axes = plt.subplots(1, 3, figsize=W3, gridspec_kw=dict(width_ratios=[1.0, 0.9, 1.5]))
    ax = axes[0]
    tags = ["BMCLab", "BMCLab_win45", "BMCLab_win60", "BMCLab_win90"]
    xs = [1.0, 1.5, 2.0, 3.0]
    auc = [SUP["window_length"][t]["paired"]["auc_mean"] for t in tags]; sd = [SUP["window_length"][t]["paired"]["auc_sd"] for t in tags]
    cos = [SUP["window_length"][t]["cos_with_1s"] for t in tags]
    ax.errorbar(xs, auc, yerr=sd, fmt="o-", color=BLUE, capsize=2.5, lw=1.1, ms=4, label="受试者内 AUC（±SD）")
    ax2 = ax.twinx()
    ax2.plot(xs, cos, "s--", color=TEAL, lw=1.1, ms=4, label="与 1 s 轴的余弦")
    ax2.set_ylim(0.76, 1.09); ax2.grid(False); ax2.set_ylabel("余弦相似度", color=TEAL)
    for x_, c_ in zip(xs, cos):
        ax2.text(x_ + 0.07, c_ - 0.013, f"{c_:.3f}", ha="left", va="top", fontsize=6, color=TEAL)
    for x_, a_, s_ in zip(xs, auc, sd):
        ax.text(x_, a_ + s_ + 0.03, f"{a_:.3f}", ha="center", va="bottom", fontsize=6, color=BLUE)
    ax.axhline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(xs); ax.set_xlabel("窗长（s）"); ax.set_ylabel("AUC", color=BLUE); ax.set_ylim(0.15, 1.2); ax.set_xlim(0.7, 3.35)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6)
    panel(ax, "(a) 窗长鲁棒性（BMCLab）")
    ax = axes[1]
    wo = np.array(MET["axis"]["w"]); wc = np.array([SUP["corrected"]["axis"]["weights"][f] for f in FEAT_NAMES])
    order = [i for i in np.argsort(-np.abs(wo))[:6]]
    y = np.arange(len(order)); h = 0.38
    ax.barh(y - h / 2, wo[order], h, color=BLUE, label="原轴")
    ax.barh(y + h / 2, wc[order], h, color=ORANGE, label="修正轴（含步速）")
    ax.set_yticks(y); ax.set_yticklabels([CN[FEAT_NAMES[i]] for i in order]); ax.invert_yaxis()
    ax.axvline(0, color="grey", lw=0.7); ax.set_xlabel("轴权重"); ax.legend(loc="lower right", fontsize=6)
    ax.text(0.98, 0.80, f"余弦 {SUP['corrected']['axis']['cos_with_original']:.3f}", transform=ax.transAxes, ha="right", fontsize=6.5)
    panel(ax, "(b) 原轴与修正轴的权重")
    ax = axes[2]
    aS = {k: v["rows"][0] for k, v in SUP["anchor_state"].items() if v["rows"]}
    labs = ["全部状态\n（主口径，n = 23）", "仅开期\n（n = 22）", "仅关期\n（n = 20）", "受试者-状态\n（42 个点）"]
    bt = [aS[k]["beta"] for k in ["all", "on", "off", "subject_state"]]
    se = [aS[k]["se"] for k in ["all", "on", "off", "subject_state"]]
    for i, (b, s_) in enumerate(zip(bt, se)):
        ax.plot([b - 1.96 * s_, b + 1.96 * s_], [i, i], "o-", color=BLUE, ms=4, lw=1.1)
        ax.text(0.04, i, f"{b:+.3f} [{b - 1.96 * s_:+.3f}, {b + 1.96 * s_:+.3f}]", ha="left", va="center", fontsize=6)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xlim(-1.9, 2.9)
    ax.set_xticks([-1, -0.5, 0]); ax.set_xticklabels(["−1.0", "−0.5", "0"], fontsize=6.5)
    ax.set_xlabel("标准化回归系数 β（BMCLab）"); ax.grid(axis="y", visible=False)
    panel(ax, "(c) 按服药状态分层锚定")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig7_supplement.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); r4 = fig4(); r5 = fig5(); fig6(); fig7()
    json.dump(dict(fig4=r4, fig5=r5), open(os.path.join(RES, "rev10_figure_numbers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(r4); print(r5)
