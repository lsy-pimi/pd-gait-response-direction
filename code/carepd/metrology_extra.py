# -*- coding: utf-8 -*-
"""补充分析：轴权重的受试者级 bootstrap 分布 + 留一受试者敏感性 + SRM 的配对 bootstrap CI。

回答审稿问题：
  Q3 方向权重的 bootstrap 稳定性如何？请提供分布而不只是余弦相似度。
  Q5 显著性检验的独立单位是否均为受试者？
  Q4 16 人推导 15 维方向，结果的可解释性边界。

口径与 metrology_recompute.py / p5_treatment_axis.py 完全一致：
  - 标准化统计量只用 BMCLab 训练折（固定不重估）
  - 轴 w = 16 名训练折配对受试者 Δ_i 的均值，单位化
  - 测量学单位 = 受试者级段均值

输出：results/metrology_extra.json
"""
import os
import sys
import json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p5_treatment_axis as P5  # noqa: E402

RNG = np.random.default_rng(20261203)
B = 2000


def subject_arrays(d, sc, mu, sigma, w):
    """按 (subject, state) 聚合到段均值，返回配对受试者的 ON/OFF 均值。"""
    subj, med, sev = d["subject"], d["medication"], d["severity"]
    seg = {}
    for s in np.unique(subj):
        for st in (0, 1):
            idx = np.where((subj == s) & (med == st))[0]
            if not len(idx):
                continue
            wl = d["walk"][idx]
            seg[(s, st)] = np.array([sc[idx][wl == k].mean() for k in np.unique(wl)])
    pairs = []
    for s in np.unique(subj):
        if (s, 0) in seg and (s, 1) in seg:
            i = np.where(subj == s)[0]
            ry, mi = sev[i], med[i]
            up_on = stats.mode(ry[mi == 0], keepdims=False).mode
            up_off = stats.mode(ry[mi == 1], keepdims=False).mode
            pairs.append(dict(subject=str(s), on=float(seg[(s, 0)].mean()),
                              off=float(seg[(s, 1)].mean()),
                              up_on=int(up_on), up_off=int(up_off)))
    return pairs, seg, subj, med


def srm(x):
    return float(x.mean() / (x.std(ddof=1) + 1e-12))


def main():
    mu, sigma, w, _ = P5.derive_axis()
    # 以排序后的受试者顺序重算差向量，避免 set 迭代顺序（PYTHONHASHSEED）影响 bootstrap 的抽样映射
    import pickle
    from train_p1 import FOLD_DIR
    from train_p2 import FIXED
    from p5_treatment_axis import load as _load
    dd = _load("BMCLab")
    split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
    tr_sub = sorted(str(x) for x in split["train"])
    Fn = (dd["feat"] - mu) / sigma
    deltas = []
    for s_ in tr_sub:
        idx = np.where((dd["subject"] == s_) & np.isin(dd["subject"], list(tr_sub)))[0]
        on, off = idx[dd["medication"][idx] == 0], idx[dd["medication"][idx] == 1]
        if len(on) and len(off):
            deltas.append(Fn[on].mean(0) - Fn[off].mean(0))
    D = np.stack(deltas)
    print(f"[固定顺序] 推导配对 {len(deltas)}，轴与 p5 一致: {np.allclose(D.mean(0) / np.linalg.norm(D.mean(0)), w)}")
    d, sc = P5.score_cohort("BMCLab", mu, sigma, w)
    pairs, seg, subj, med = subject_arrays(d, sc, mu, sigma, w)
    dz = np.array([p["on"] - p["off"] for p in pairs])
    du = np.array([p["up_on"] - p["up_off"] for p in pairs])
    n = len(pairs)

    # ---------- 1) 轴权重的受试者级 bootstrap ----------
    W = np.zeros((B, D.shape[1]))
    for b in range(B):
        idx = RNG.integers(0, D.shape[0], D.shape[0])
        m = D[idx].mean(0)
        W[b] = m / (np.linalg.norm(m) + 1e-12)
    lo, hi = np.percentile(W, [2.5, 97.5], axis=0)
    cos_b = W @ w
    axis = []
    for j, name in enumerate(P5.FEAT_NAMES):
        axis.append(dict(feature=name, w=round(float(w[j]), 3),
                         lo=round(float(lo[j]), 3), hi=round(float(hi[j]), 3),
                         p_pos=round(float((W[:, j] > 0).mean()), 3)))
    axis.sort(key=lambda r: -abs(r["w"]))
    n_cross = sum(1 for r in axis if r["lo"] < 0 < r["hi"])
    print(f"[轴 bootstrap] B={B}, 余弦相似度中位数 {np.median(cos_b):.4f} "
          f"[{np.percentile(cos_b, 2.5):.4f}, {np.percentile(cos_b, 97.5):.4f}]")
    print(f"[轴 bootstrap] 15 维中区间跨零 {n_cross} 维")
    for r in axis[:6]:
        print(f"   {r['feature']:14s} w={r['w']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] P(>0)={r['p_pos']:.2f}")

    # ---------- 2) SRM 的配对 bootstrap（受试者级重抽） ----------
    def boot_pair_stat(idx):
        a, b = dz[idx], du[idx]
        # UPDRS 改善为负，方向改善为正，取绝对值后比较尺度
        return abs(srm(a)), abs(srm(b)), (a > 0).mean(), (b < 0).mean()

    stats_b = np.array([boot_pair_stat(RNG.integers(0, n, n)) for _ in range(B)])
    srm_dir_b, srm_up_b, det_dir_b, det_up_b = stats_b.T
    srm_dir, srm_up = abs(srm(dz)), abs(srm(du))
    print(f"[SRM] 方向 {srm_dir:.3f} [{np.percentile(srm_dir_b, 2.5):.3f}, "
          f"{np.percentile(srm_dir_b, 97.5):.3f}]  "
          f"量表 {srm_up:.3f} [{np.percentile(srm_up_b, 2.5):.3f}, {np.percentile(srm_up_b, 97.5):.3f}]")
    ratio_b = srm_dir_b / (srm_up_b + 1e-12)
    print(f"[SRM 比值] {srm_dir / srm_up:.2f} [{np.percentile(ratio_b, 2.5):.2f}, "
          f"{np.percentile(ratio_b, 97.5):.2f}]  P(>1)={float((ratio_b > 1).mean()):.3f}")
    det_diff_b = det_dir_b - det_up_b
    print(f"[检出率差] {(dz > 0).mean() - (du < 0).mean():+.3f} [{np.percentile(det_diff_b, 2.5):+.3f}, "
          f"{np.percentile(det_diff_b, 97.5):+.3f}]")

    # 受试者内 AUC 的受试者级 bootstrap（每人一个 AUC，等权）
    per_auc = np.array([roc_auc_score([1, 0], [p["on"], p["off"]]) for p in pairs])
    auc_b = np.array([per_auc[RNG.integers(0, n, n)].mean() for _ in range(B)])
    print(f"[AUC] {per_auc.mean():.3f} [{np.percentile(auc_b, 2.5):.3f}, "
          f"{np.percentile(auc_b, 97.5):.3f}]")

    # 冻结步态亚组（fo 为窗口级标签，取受试者多数）
    fo = d["fo"]
    subj_lab = {}
    for s in np.unique(subj):
        i = np.where(subj == s)[0]
        subj_lab[str(s)] = int(np.round(fo[i].mean()))
    grp = np.array([subj_lab[p["subject"]] for p in pairs])
    subgroup = {}
    for g, name in ((1, "freezer"), (0, "nonfreezer")):
        m = grp == g
        subgroup[name] = dict(n=int(m.sum()),
                              srm_dir=float(srm(dz[m])), srm_up=float(abs(srm(du[m]))),
                              det_dir=float((dz[m] > 0).mean()), det_up=float((du[m] < 0).mean()))
        print(f"[亚组] {name}: n={m.sum()} 方向 SRM {srm(dz[m]):+.2f} / 量表 {srm(du[m]):+.2f}")

    # ---------- 3) 留一受试者敏感性 ----------
    loso = []
    for i in range(n):
        keep = np.setdiff1d(np.arange(n), [i])
        a, b = dz[keep], du[keep]
        aucs = [roc_auc_score([1] * 1 + [0] * 1, [pairs[j]["on"], pairs[j]["off"]])
                for j in keep]
        loso.append(dict(dropped=pairs[i]["subject"],
                         srm_dir=abs(srm(a)), srm_up=abs(srm(b)),
                         ratio=abs(srm(a)) / abs(srm(b)),
                         det_dir=float((a > 0).mean()), det_up=float((b < 0).mean()),
                         auc=float(np.mean(aucs))))
    for k in ("srm_dir", "ratio", "auc", "det_dir"):
        v = np.array([r[k] for r in loso])
        print(f"[LOSO] {k:8s} 全样本之外的范围 {v.min():.3f}–{v.max():.3f}（全样本 "
              f"{dict(srm_dir=srm_dir, ratio=srm_dir / srm_up, auc=0.739, det_dir=0.789)[k]:.3f}）")

    # ---------- 4) 精确 McNemar ----------
    a = dz > 0
    b = du < 0
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    from scipy.stats import binomtest
    pm = binomtest(n10, n10 + n01, 0.5).pvalue
    print(f"[McNemar 精确] 仅方向检出 {n10}，仅量表检出 {n01}，p={pm:.4f}")

    np.save(os.path.join(HERE, "results", "axis_cos_boot.npy"), cos_b)

    out = dict(
        axis_bootstrap=dict(B=B, n_derivation=len(deltas), features=axis,
                            n_cross_zero=int(n_cross),
                            cos_median=float(np.median(cos_b)),
                            cos_lo=float(np.percentile(cos_b, 2.5)),
                            cos_hi=float(np.percentile(cos_b, 97.5))),
        srm_bootstrap=dict(n=int(n), srm_dir=srm_dir, srm_dir_lo=float(np.percentile(srm_dir_b, 2.5)),
                           srm_dir_hi=float(np.percentile(srm_dir_b, 97.5)),
                           srm_up=srm_up, srm_up_lo=float(np.percentile(srm_up_b, 2.5)),
                           srm_up_hi=float(np.percentile(srm_up_b, 97.5)),
                           ratio=srm_dir / srm_up,
                           ratio_lo=float(np.percentile(ratio_b, 2.5)),
                           ratio_hi=float(np.percentile(ratio_b, 97.5)),
                           p_ratio_gt1=float((ratio_b > 1).mean())),
        loso_sensitivity=loso,
        loso_range={k: [float(min(r[k] for r in loso)), float(max(r[k] for r in loso))]
                    for k in ("srm_dir", "ratio", "auc", "det_dir", "det_up")},
        mcnemar=dict(only_dir=n10, only_scale=n01, p=float(pm)),
        detection=dict(diff=float((dz > 0).mean() - (du < 0).mean()),
                       lo=float(np.percentile(det_diff_b, 2.5)),
                       hi=float(np.percentile(det_diff_b, 97.5)),
                       dir_rate=float((dz > 0).mean()), up_rate=float((du < 0).mean())),
        subgroup=subgroup,
        note="受试者级重抽；轴 bootstrap 固定训练折 mu/sigma，仅重抽 16 名推导受试者",
    )
    p = os.path.join(HERE, "results", "metrology_extra.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
