"""服药 0.956 的来源诊断：药理效应 vs 受试者风格捷径。

输入：train_p1.py --save-pred 产出的 preds_*.npz（含逐窗 med_prob / subject / walk / feat_raw）。
输出：
1. 受试者内 AUC：同一受试者内部，med_prob 区分 ON/OFF 窗口的能力（药理效应证据）
2. 配对概率差 + Wilcoxon + Cohen's d
3. ICC 分解：预测概率有多少由受试者身份决定（风格捷径证据）
4. 受试者级 mean(prob) 与 OFF 占比的相关（基率预测证据）
5. 15 维特征的受试者内 ON/OFF 配对差异（生理机制证据）
6. 多数类基线（窗级）
"""
import paths as _paths
import os
import sys
import numpy as np
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import roc_auc_score, accuracy_score

RES = str(_paths.RES)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


def icc1(x, groups):
    """单因素随机效应 ICC(1)：between/(between+within)。"""
    x = np.asarray(x, float)
    groups = np.asarray(groups)
    us = np.unique(groups)
    k = len(us)
    n = len(x)
    grand = x.mean()
    ss_b = sum((x[groups == g].mean() - grand) ** 2 * (groups == g).sum() for g in us)
    ss_w = sum(((x[groups == g] - x[groups == g].mean()) ** 2).sum() for g in us)
    ms_b = ss_b / max(k - 1, 1)
    ms_w = ss_w / max(n - k, 1)
    n0 = (n - (sum((groups == g).sum() ** 2 for g in us) / n)) / max(k - 1, 1)
    denom = ms_b + (n0 - 1) * ms_w
    return (ms_b - ms_w) / denom if denom > 0 else 0.0


def main(path):
    d = np.load(path)
    subj, prob, y, feat = d["subject"], d["med_prob"], d["med_true"], d["feat_raw"]
    ok = y >= 0
    subj, prob, y, feat = subj[ok], prob[ok], y[ok], feat[ok]

    print(f"文件: {os.path.basename(path)}  窗口={len(y)}  受试者={len(np.unique(subj))}")
    print(f"窗级准确率(0.5阈值) = {accuracy_score(y, (prob > 0.5).astype(int)):.3f}")
    print(f"窗级 AUC = {roc_auc_score(y, prob):.3f}")

    # 多数类基线
    maj = np.zeros_like(y)
    for s in np.unique(subj):
        idx = subj == s
        maj[idx] = int(np.bincount(y[idx].astype(int)).argmax())
    print(f"多数类基线(窗级) = {accuracy_score(y, maj):.3f}")

    # ---- 1/2. 受试者内 AUC 与配对差 ----
    aucs, gaps, n_on, n_off = [], [], [], []
    for s in np.unique(subj):
        idx = subj == s
        ys, ps = y[idx], prob[idx]
        if len(np.unique(ys)) < 2:
            continue
        aucs.append(roc_auc_score(ys, ps))
        gaps.append(ps[ys == 1].mean() - ps[ys == 0].mean())
        n_on.append((ys == 0).sum())
        n_off.append((ys == 1).sum())
    aucs, gaps = np.array(aucs), np.array(gaps)
    print(f"\n受试者内 AUC: n={len(aucs)} 均值={aucs.mean():.3f} 中位={np.median(aucs):.3f} "
          f"范围=[{aucs.min():.3f}, {aucs.max():.3f}]")
    print(f"配对概率差 (OFF-ON): 均值={gaps.mean():.3f}  Cohen's d={cohen_d(gaps, np.zeros_like(gaps)):.3f}")
    try:
        print(f"Wilcoxon (gap vs 0): p={wilcoxon(gaps).pvalue:.2e}")
    except Exception as e:
        print("Wilcoxon 失败", e)

    # 置换检验：受试者内打乱标签，看 AUC 是否仍高
    rng = np.random.default_rng(0)
    null_aucs = []
    for _ in range(200):
        ns = []
        for s in np.unique(subj):
            idx = subj == s
            ys, ps = y[idx], prob[idx]
            if len(np.unique(ys)) < 2:
                continue
            ns.append(roc_auc_score(rng.permutation(ys), ps))
        null_aucs.append(np.mean(ns))
    null_aucs = np.array(null_aucs)
    p_perm = (null_aucs >= aucs.mean()).mean()
    print(f"置换检验: 观测 {aucs.mean():.3f} vs 零分布 {null_aucs.mean():.3f}±{null_aucs.std():.3f}, p={p_perm:.4f}")

    # ---- 3. ICC ----
    print(f"\nICC(1) 预测概率按受试者 = {icc1(prob, subj):.3f}  (高→受试者身份主导)")
    print(f"ICC(1) 真实标签按受试者 = {icc1(y, subj):.3f}")

    # ---- 4. 受试者级基率相关 ----
    us = np.unique(subj)
    mp = np.array([prob[subj == s].mean() for s in us])
    off_frac = np.array([(y[subj == s] == 1).mean() for s in us])
    r, p = spearmanr(mp, off_frac)
    print(f"受试者级 mean(prob) vs OFF 占比: Spearman r={r:.3f}, p={p:.3f}  (接近1→基率预测)")

    # ---- 5. 特征配对 ----
    feat_names = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
                  "step_time", "speed", "foot_lift", "stoop", "arm_swing",
                  "eMoS_min", "eMoS_std", "stride_cv", "step_asym", "head_range"]
    print("\n15 维特征的受试者内 ON/OFF 配对差异 (OFF-ON, 标准化):")
    rows = []
    for j in range(feat.shape[1]):
        diffs = []
        for s in us:
            idx = subj == s
            ys, fs = y[idx], feat[idx, j]
            if len(np.unique(ys)) < 2:
                continue
            diffs.append(fs[ys == 1].mean() - fs[ys == 0].mean())
        diffs = np.array(diffs)
        sd = feat[:, j].std() + 1e-8
        dz = diffs.mean() / sd
        try:
            pv = wilcoxon(diffs).pvalue
        except Exception:
            pv = 1.0
        rows.append((feat_names[j] if j < len(feat_names) else f"f{j}", dz, pv))
    for name, dz, pv in sorted(rows, key=lambda t: -abs(t[1])):
        star = "*" if pv < 0.05 else ""
        print(f"  {name:14s} d={dz:+.3f} p={pv:.3f} {star}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "preds_BMCLab_6fold_seed0.npz")
    main(path)
