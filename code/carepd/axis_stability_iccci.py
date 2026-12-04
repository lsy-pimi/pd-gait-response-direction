# -*- coding: utf-8 -*-
"""审稿回复 B 类：治疗响应轴稳定性 + ICC 置信区间。

三块分析（全部复用现有数据，不需重训）：
1. LOSO 重构轴稳定性：逐一剔除 16 名推导受试者重估轴，与全轴比较余弦相似度、
   top 权重秩相关，并在该受试者上重算轴方向一致性（个体 Δ·w 符号）。
2. Bootstrap CI：对 16 个 ON−OFF 差向量 bootstrap（2000 次），给出
   AUC、SRM、ON>OFF 检出率、top 特征权重的 95% 百分位 CI。
3. ICC 置信区间：
   (a) 服药标签 ICC(1)=0.118（摘要所引，analyze_med_paired 口径，按受试者分组）；
   (b) 轴分数 ICC(1,1)=0.884/0.856（p6_metrology 口径，同状态重复 walk）。
   两者用 bootstrap（受试者重采样）给 95% CI，并明确类型与方差分解含义。

输出：results/axis_stability_iccci.json + 打印到 results/axis_stability_iccci.log
"""
import os
import sys
import json
import pickle
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_p1 import PROC, FOLD_DIR
from train_p2 import FIXED
from p5_treatment_axis import derive_axis, score_cohort, FEAT_NAMES
from p6_metrology import walk_level_scores, icc1

rng = np.random.default_rng(20261201)
N_BOOT = 2000

out = {}


def pct_ci(x):
    x = np.asarray(x, float)
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


# ---------- 复用轴推导数据 ----------
d = np.load(os.path.join(PROC, "BMCLab.npz"))
feat, med, subj = d["feat"], d["medication"], d["subject"]
split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
tr_sub = sorted(set(str(s) for s in split["train"]))
tr_mask = np.array([s in tr_sub for s in subj])
mu = feat[tr_mask].mean(0)
sigma = feat[tr_mask].std(0) + 1e-5
Fn = (feat - mu) / sigma

# 16 名推导受试者的 ON−OFF 差向量（与 derive_axis 完全一致）
deltas, owners = [], []
for s in tr_sub:
    idx = np.where(tr_mask & (subj == s))[0]
    on, off = idx[med[idx] == 0], idx[med[idx] == 1]
    if len(on) and len(off):
        deltas.append(Fn[on].mean(0) - Fn[off].mean(0))
        owners.append(s)
D = np.stack(deltas)
w_full = D.mean(0) / np.linalg.norm(D.mean(0))
print(f"[轴] 推导受试者 {len(D)}，与 p5 日志一致" if len(D) == 16 else f"[轴] 推导受试者 {len(D)}（注意：非16）")

# ---------- 1. LOSO 重构轴稳定性 ----------
cos_vals = []
rank_corr = []
sign_flips = []  # 被剔除受试者的 Δ 在新轴上的投影符号
for i in range(len(D)):
    w_i = D[np.arange(len(D)) != i].mean(0)
    w_i = w_i / np.linalg.norm(w_i)
    cos_vals.append(float(w_i @ w_full))
    # top-8 权重秩相关（按绝对值排序的名次）
    a = np.argsort(-np.abs(w_full)); b = np.argsort(-np.abs(w_i))
    ra = np.empty(len(a), int); rb = np.empty(len(b), int)
    ra[a] = np.arange(len(a)); rb[b] = np.arange(len(b))
    rank_corr.append(float(stats.spearmanr(ra, rb).statistic))
    sign_flips.append(float(D[i] @ w_i > 0))

out["loso_axis"] = {
    "n": len(D),
    "cosine_to_full": {"mean": round(float(np.mean(cos_vals)), 4),
                       "min": round(float(np.min(cos_vals)), 4),
                       "range": [round(float(np.min(cos_vals)), 4), round(float(np.max(cos_vals)), 4)]},
    "top8_rank_rho": {"median": round(float(np.median(rank_corr)), 4),
                      "range": [round(float(np.min(rank_corr)), 4), round(float(np.max(rank_corr)), 4)]},
    "heldout_delta_positive_rate": round(float(np.mean(sign_flips)), 4),
}
print(f"[LOSO 轴] cos 与全轴 {np.mean(cos_vals):.3f} (range {np.min(cos_vals):.3f}–{np.max(cos_vals):.3f}); "
      f"top8 秩相关中位 {np.median(rank_corr):.3f}; 留出 Δ 正向率 {np.mean(sign_flips):.1%}")

# ---------- 2. Bootstrap CI（轴推导样本）----------
# 内部配对 AUC / SRM：用全 BMCLab 的 ON/OFF 窗口，按受试者重采样
d_all, sc_all = score_cohort("BMCLab", mu, sigma, w_full)
med_all, subj_all = d_all["medication"], d_all["subject"]
paired_sub = sorted(set(str(s) for s in subj_all
                        if len(np.where(subj_all == s)[0][med_all[np.where(subj_all == s)[0]] == 0]) and
                           len(np.where(subj_all == s)[0][med_all[np.where(subj_all == s)[0]] == 1])))
# 受试者级 AUC / Δz（与 internal_validation 一致）
sub_auc, sub_dz = [], []
for s in paired_sub:
    idx = np.where(subj_all == s)[0]
    on, off = idx[med_all[idx] == 0], idx[med_all[idx] == 1]
    y = np.r_[np.ones(len(on)), np.zeros(len(off))]
    sub_auc.append(roc_auc_score(y, np.r_[sc_all[on], sc_all[off]]))
    sub_dz.append(sc_all[on].mean() - sc_all[off].mean())
sub_auc = np.array(sub_auc); sub_dz = np.array(sub_dz)
obs_auc = sub_auc.mean()
obs_srm = sub_dz.mean() / (sub_dz.std(ddof=1) + 1e-8)
obs_det = float(np.mean(sub_dz > 0))
obs_w = np.abs(w_full[np.argsort(-np.abs(w_full))[:3]])

boot_auc, boot_srm, boot_det, boot_w = [], [], [], []
for _ in range(N_BOOT):
    pick = rng.integers(0, len(D), len(D))
    Dw = D[pick]
    m = Dw.mean(0)
    if np.linalg.norm(m) < 1e-10:
        continue
    wb = m / np.linalg.norm(m)
    # 轴权重 top3 绝对值
    boot_w.append(np.abs(wb[np.argsort(-np.abs(wb))[:3]]))
    # 用该 bootstrap 轴在配对受试者上重算 AUC / Δz（受试者重采样）
    sp = rng.integers(0, len(paired_sub), len(paired_sub))
    aucs, dzs = [], []
    for j in sp:
        s = paired_sub[j]
        idx = np.where(subj_all == s)[0]
        on, off = idx[med_all[idx] == 0], idx[med_all[idx] == 1]
        sc = ((d_all["feat"] - mu) / sigma) @ wb
        y = np.r_[np.ones(len(on)), np.zeros(len(off))]
        aucs.append(roc_auc_score(y, np.r_[sc[on], sc[off]]))
        dzs.append(sc[on].mean() - sc[off].mean())
    aucs, dzs = np.array(aucs), np.array(dzs)
    boot_auc.append(aucs.mean())
    boot_srm.append(dzs.mean() / (dzs.std(ddof=1) + 1e-8))
    boot_det.append(np.mean(dzs > 0))

boot_w = np.array(boot_w)
out["bootstrap_axis"] = {
    "n_boot": N_BOOT,
    "AUC": {"est": round(float(obs_auc), 4), "CI95": pct_ci(boot_auc)},
    "SRM": {"est": round(float(obs_srm), 4), "CI95": pct_ci(boot_srm)},
    "detection_rate": {"est": round(float(obs_det), 4), "CI95": pct_ci(boot_det)},
    "top3_abs_weights": {
        FEAT_NAMES[j]: {"est": round(float(obs_w[k]), 4), "CI95": pct_ci(boot_w[:, k])}
        for k, j in enumerate(np.argsort(-np.abs(w_full))[:3])
    },
}
print(f"[Bootstrap 轴] AUC {obs_auc:.3f} {pct_ci(boot_auc)}; SRM {obs_srm:.3f} {pct_ci(boot_srm)}; "
      f"检出率 {obs_det:.1%} {pct_ci(boot_det)}")

# ---------- 3. ICC 置信区间 ----------
# (a) 服药标签 ICC(1)（摘要 0.118，按受试者分组）
preds = np.load(os.path.join(HERE, "results", "preds_BMCLab_6fold_seed0.npz"))
y_med, sub_med = preds["med_true"], preds["subject"]
ok = y_med >= 0
y_med, sub_med = y_med[ok], sub_med[ok]


def icc1_groups(x, groups):
    """与 analyze_med_paired.icc1 一致的单因素随机效应 ICC(1)。"""
    x = np.asarray(x, float); groups = np.asarray(groups)
    us = np.unique(groups); k = len(us); n = len(x)
    grand = x.mean()
    ss_b = sum((x[groups == g].mean() - grand) ** 2 * (groups == g).sum() for g in us)
    ss_w = sum(((x[groups == g] - x[groups == g].mean()) ** 2).sum() for g in us)
    ms_b, ms_w = ss_b / max(k - 1, 1), ss_w / max(n - k, 1)
    n0 = (n - (sum((groups == g).sum() ** 2 for g in us) / n)) / max(k - 1, 1)
    den = ms_b + (n0 - 1) * ms_w
    return (ms_b - ms_w) / den if den > 0 else 0.0


obs_icc_med = icc1_groups(y_med, sub_med)
boot_icc_med = []
us_med = np.unique(sub_med)
for _ in range(N_BOOT):
    pick = rng.choice(us_med, len(us_med), replace=True)
    xx, gg = [], []
    for j, s in enumerate(pick):
        idx = sub_med == s
        xx.append(y_med[idx]); gg.append(np.full(idx.sum(), j))
    boot_icc_med.append(icc1_groups(np.concatenate(xx), np.concatenate(gg)))
out["ICC_medication_label"] = {
    "type": "ICC(1), one-way random effects; groups = subject; x = binary medication label",
    "meaning": "between-subject share of label variance; low value → little subject-level clustering",
    "est": round(float(obs_icc_med), 4), "CI95": pct_ci(boot_icc_med),
}
print(f"[ICC 服药标签] ICC(1)={obs_icc_med:.3f} {pct_ci(boot_icc_med)}")

# (b) 轴分数 ICC(1,1)（同状态重复 walk）
wl = walk_level_scores("BMCLab", mu, sigma, w_full)
boot_icc_axis = {}
for state, name in ((0, "ON"), (1, "OFF")):
    groups = [np.array(v) for (s, m), v in wl.items() if m == state and len(v) >= 2]
    icc, sem, msw, msb, k = icc1(groups)
    subj_boot = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        gs = [groups[j] for j in pick]
        if len(gs) < 2 or sum(len(g) for g in gs) <= len(gs):
            continue
        subj_boot.append(icc1(gs)[0])
    boot_icc_axis[name] = {"est": round(float(icc), 4), "CI95": pct_ci(subj_boot),
                           "SEM": round(float(sem), 4), "mean_walks_per_subject": round(float(k), 2)}
    print(f"[ICC 轴 {name}] ICC(1,1)={icc:.3f} {pct_ci(subj_boot)}")
out["ICC_axis_walk"] = {
    "type": "ICC(1,1), one-way random effects; groups = subject within same medication state; x = walk-level axis score",
    **boot_icc_axis,
}

# ---------- 保存 ----------
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "axis_stability_iccci.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved results/axis_stability_iccci.json")
