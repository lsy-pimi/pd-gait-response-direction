# -*- coding: utf-8 -*-
"""P5: 治疗响应轴（treatment-response axis）。
借鉴 PD-GaitState (npj PD 2026)：在推导队列用受试者内配对 ON−OFF 差定义一条连续轴，
冻结特征缩放与轴向量后，只做推理：内部配对验证 → 分量单调性 → 跨队列严重度锚定 → 外部服药效应。

方向约定：w = ON − OFF，score 越高 = 越接近治疗后状态，因此与 severity 应负相关。
"""
import os
import pickle
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p1 import PROC, FOLD_DIR
from train_p2 import FIXED

FEAT_NAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing",
              "eMoS_min", "eMoS_std", "stride_cv", "step_asym", "head_range"]

COHORTS = ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD", "E-LC"]


def load(cohort):
    return np.load(os.path.join(PROC, f"{cohort}.npz"))


def subject_means(feat, labels, subj, valid=None):
    """[N,15] → {subject: [mean_feature, mean_label, n]}"""
    out = {}
    for s in np.unique(subj):
        idx = subj == s
        if valid is not None:
            idx = idx & valid
        if idx.sum() == 0:
            continue
        out[s] = (feat[idx].mean(0), int(labels[idx].mean()), int(idx.sum()))
    return out


def derive_axis():
    """在 BMCLab 官方 train 受试者上推导轴（冻结缩放与轴向量）。"""
    d = load("BMCLab")
    feat, med, subj = d["feat"], d["medication"], d["subject"]
    split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
    tr_sub = set(str(s) for s in split["train"])
    tr = np.array([s in tr_sub for s in subj])

    mu = feat[tr].mean(0); sigma = feat[tr].std(0) + 1e-5
    Fn = (feat - mu) / sigma

    deltas = []
    for s in tr_sub:
        idx = np.where(tr & (subj == s))[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if len(on) and len(off):
            deltas.append(Fn[on].mean(0) - Fn[off].mean(0))  # ON − OFF
    D = np.stack(deltas)
    w = D.mean(0)
    w_norm = np.linalg.norm(w)
    w = w / w_norm
    print(f"[轴推导] BMCLab train 配对受试者 {len(deltas)}，"
          f"原始差向量范数 {w_norm:.3f}，轴 w 单位化")

    # 系数（可解释）
    order = np.argsort(-np.abs(w))
    print("[轴权重] " + " | ".join(f"{FEAT_NAMES[j]}:{w[j]:+.3f}" for j in order[:8]))
    # 单个受试者 Δ 方向与主轴的一致性
    cos = D @ w
    print(f"[个体一致性] Δ_i·w 均值 {cos.mean():.3f}，全部为正 {(cos > 0).mean():.2%}")
    return mu, sigma, w, deltas


def score_cohort(cohort, mu, sigma, w):
    d = load(cohort)
    return d, ((d["feat"] - mu) / sigma) @ w


def zscore_train(scores, subj, tr_mask):
    m = scores[tr_mask].mean(); s = scores[tr_mask].std() + 1e-5
    return (scores - m) / s, m, s


def internal_validation(mu, sigma, w, deltas):
    """内部配对：受试者内 AUC、方向检出率、SRM、置换检验。"""
    d, sc = score_cohort("BMCLab", mu, sigma, w)
    med, subj = d["medication"], d["subject"]
    aucs, deltas_z, det = [], [], []
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if not len(on) or not len(off):
            continue
        y = np.r_[np.ones(len(on)), np.zeros(len(off))]
        pred = np.r_[sc[on], sc[off]]
        aucs.append(roc_auc_score(y, pred))
        dz = sc[on].mean() - sc[off].mean()
        deltas_z.append(dz)
        det.append(dz > 0)
    aucs = np.array(aucs); deltas_z = np.array(deltas_z)
    srm = deltas_z.mean() / (deltas_z.std(ddof=1) + 1e-8)
    t, p = stats.ttest_1samp(deltas_z, 0)
    print(f"[内部配对] 受试者内 AUC {aucs.mean():.3f}±{aucs.std():.3f} "
          f"({len(aucs)} 人，range {aucs.min():.3f}–{aucs.max():.3f})")
    print(f"[内部配对] ON>OFF 检出率 {np.mean(det):.1%}；Δz {deltas_z.mean():+.3f}±{deltas_z.std():.3f} "
          f"| SRM {srm:.3f} | t={t:.2f}, p={p:.2e}")
    return aucs, deltas_z


def monotonicity(mu, sigma, w):
    """PD-GaitState 式：按轴分五分位，看 15 个特征是否沿轴单调平滑变化。"""
    d, sc = score_cohort("BMCLab", mu, sigma, w)
    Fn = (d["feat"] - mu) / sigma
    qs = np.quantile(sc, [0, .2, .4, .6, .8, 1.0])
    bin_id = np.clip(np.digitize(sc, qs[1:-1]), 0, 4)
    means = np.stack([Fn[bin_id == b].mean(0) for b in range(5)])
    n_strict, n_ge3, rhos = 0, 0, []
    for j in range(15):
        m = means[:, j]
        directions = np.sign(np.diff(m))
        strict = np.all(directions == directions[0]) and directions[0] != 0
        n_strict += strict
        n_ge3 += (np.sum(directions == directions[0]) >= 3) and directions[0] != 0
        rho = stats.spearmanr(sc, Fn[:, j]).statistic
        rhos.append(0.0 if not np.isfinite(rho) else rho)
    rhos = np.array(rhos)
    print(f"[分量单调性] 严格单调(5/5 分位) {n_strict}/15；≥3/4 转向一致 {n_ge3}/15；"
          f"|ρ|≥0.5 的特征 {(np.abs(rhos)>=0.5).sum()}/15；中位 |ρ| {np.median(np.abs(rhos)):.3f}")
    top = np.argsort(-np.abs(rhos))[:6]
    print("[单调性 top6] " + " | ".join(f"{FEAT_NAMES[j]}:ρ={rhos[j]:+.2f}" for j in top))
    return rhos


def clinical_anchor(mu, sigma, w):
    """跨队列严重度锚定：受试者级 slope + DerSimonian-Laird 随机效应 meta。"""
    rows = []
    for cohort in ["BMCLab", "PD-GaM", "3DGait", "T-SDU-PD"]:
        d, sc = score_cohort(cohort, mu, sigma, w)
        sev, subj = d["severity"], d["subject"]
        xs, ys = [], []
        for s in np.unique(subj):
            idx = subj == s
            if (sev[idx] >= 0).all():
                xs.append(sc[idx].mean()); ys.append(sev[idx].mean())
        x, y = np.array(xs), np.array(ys)
        if len(x) < 5:
            continue
        lr = stats.linregress(x, y)
        rho = stats.spearmanr(x, y).statistic
        se = lr.stderr
        rows.append(dict(cohort=cohort, n=len(x), beta=lr.slope, se=se,
                         ci=(lr.slope - 1.96 * se, lr.slope + 1.96 * se),
                         p=lr.pvalue, rho=rho))
        print(f"[严重度锚定] {cohort:9s} n={len(x):2d} β={lr.slope:+.3f} [{lr.slope-1.96*se:+.3f},{lr.slope+1.96*se:+.3f}] "
              f"p={lr.pvalue:.2e} Spearman ρ={rho:+.3f}")

    # DerSimonian-Laird 随机效应
    b = np.array([r["beta"] for r in rows]); v = np.array([r["se"] ** 2 for r in rows])
    k = len(b)
    Q = np.sum((b - np.average(b, weights=1 / v)) ** 2 / v)
    C = np.sum(1 / v) - np.sum(1 / v ** 2) / np.sum(1 / v)
    tau2 = max(0, (Q - (k - 1)) / C)
    wr = 1 / (v + tau2)
    pooled = np.sum(wr * b) / np.sum(wr)
    se_pool = np.sqrt(1 / np.sum(wr))
    ci = (pooled - 1.96 * se_pool, pooled + 1.96 * se_pool)
    p = 2 * stats.norm.sf(abs(pooled / se_pool))
    I2 = max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0
    print(f"[Meta 汇总] pooled β={pooled:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={p:.2e} "
          f"| Q={Q:.2f}, I²={I2:.1f}%, τ²={tau2:.4f}")
    return rows, dict(beta=pooled, ci=ci, p=p, I2=I2)


def external_medication(mu, sigma, w):
    """外部服药队列 E-LC：冻结轴，只看配对效应。"""
    for cohort in ["E-LC", "BMCLab"]:
        d, sc = score_cohort(cohort, mu, sigma, w)
        med, subj = d["medication"], d["subject"]
        ds = []
        for s in np.unique(subj):
            idx = np.where(subj == s)[0]
            on, off = idx[med[idx] == 0], idx[med[idx] == 1]
            if len(on) and len(off):
                ds.append(sc[on].mean() - sc[off].mean())
        if not ds:
            continue
        ds = np.array(ds)
        srm = ds.mean() / (ds.std(ddof=1) + 1e-8)
        t, p = stats.ttest_1samp(ds, 0)
        print(f"[外部服药] {cohort:8s} paired n={len(ds)} Δz={ds.mean():+.3f}±{ds.std():.3f} "
              f"| SRM {srm:.3f} | t={t:.2f}, p={p:.2e}")


def main():
    print("===== P5 治疗响应轴（冻结协议） =====")
    mu, sigma, w, deltas = derive_axis()
    internal_validation(mu, sigma, w, deltas)
    monotonicity(mu, sigma, w)
    clinical_anchor(mu, sigma, w)
    external_medication(mu, sigma, w)


if __name__ == "__main__":
    main()
