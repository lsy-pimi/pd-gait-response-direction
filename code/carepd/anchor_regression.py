"""锚定效度：方向分数对 UPDRS 步态评分的标准化回归 + 三队列随机效应合并。

为什么单独写这个脚本：正文 5.3 的 β（−0.474 / −0.338 / −0.971，合并 −0.563，I²=87.8%）
在仓库里没有对应实现，数值此前只硬编码在 make_m7_figures.py 的列表里，无法复现。
本脚本按 3.4 节写明的定义重做，并把每种口径都落盘，便于逐一对照。

定义（与 3.4 节一致）：
  s_i      = 第 i 名受试者全部窗口方向分数的均值（主口径）；
             敏感性口径：先按段取均值再对段取平均
  UPDRS_i  = 该受试者段级标签的众数（主口径）；敏感性口径：段级标签均值
  每个队列内部分别把 s 与 UPDRS 标准化（z 分数，ddof=1），再做 OLS
  β1 即"每提高 1 个标准差评分，方向分数变化多少个标准差"
  三队列用 DerSimonian–Laird 随机效应合并，报告 Q、I²、τ²

用法：
    python anchor_regression.py            # 打印主口径与敏感性口径
    python anchor_regression.py --save     # 另存 results/anchor.json
"""
import os, sys, json
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p5_treatment_axis as P5

PROC = os.path.join(HERE, "..", "..", "data", "CARE-PD", "processed")
COHORTS = ["BMCLab", "PD-GaM", "3DGait"]


def subject_rows(name, mu, sigma, w, score_agg="win", label_agg="mode"):
    """返回 [(score_i, updrsi_i), ...]，每个受试者一行。"""
    d, sc = P5.score_cohort(name, mu, sigma, w)
    subj, sev, walk = d["subject"], d["severity"], d["walk"]
    rows = []
    for s in np.unique(subj):
        m = subj == s
        v = sev[m][sev[m] >= 0]
        if len(v) == 0:
            continue
        if score_agg == "win":
            score = float(sc[m].mean())
        else:  # 段级先平均，再对段平均
            score = float(np.mean([sc[m][walk[m] == k].mean() for k in np.unique(walk[m])]))
        if label_agg == "mode":
            up = float(np.bincount(v.astype(int), minlength=4).argmax())
        else:
            up = float(v.mean())
        rows.append((score, up))
    return np.array(rows)


def fit_cohort(rows):
    x = (rows[:, 1] - rows[:, 1].mean()) / rows[:, 1].std(ddof=1)
    y = (rows[:, 0] - rows[:, 0].mean()) / rows[:, 0].std(ddof=1)
    lr = stats.linregress(x, y)
    return dict(n=int(len(rows)), beta=float(lr.slope), se=float(lr.stderr),
                p=float(lr.pvalue), r2=float(lr.rvalue ** 2))


def dl_pool(fits):
    """DerSimonian–Laird 随机效应合并。"""
    y = np.array([f["beta"] for f in fits])
    v = np.array([f["se"] ** 2 for f in fits])
    wt = 1 / v
    fe = (wt * y).sum() / wt.sum()
    Q = float((wt * (y - fe) ** 2).sum())
    k = len(y)
    C = wt.sum() - (wt ** 2).sum() / wt.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C)
    wr = 1 / (v + tau2)
    mu = (wr * y).sum() / wr.sum()
    se = float(np.sqrt(1 / wr.sum()))
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    z = mu / se
    return dict(beta=float(mu), se=se, lo=float(mu - 1.96 * se), hi=float(mu + 1.96 * se),
                p=float(2 * (1 - stats.norm.cdf(abs(z)))), Q=Q, tau2=float(tau2),
                I2=float(I2), k=k,
                Q_p=float(1 - stats.chi2.cdf(Q, k - 1)))


def run(score_agg, label_agg, drop_grade0=False):
    mu, sigma, w, _ = P5.derive_axis()
    fits = {}
    for name in COHORTS:
        rows = subject_rows(name, mu, sigma, w, score_agg, label_agg)
        if drop_grade0:
            rows = rows[rows[:, 1] > 0]
        fits[name] = fit_cohort(rows)
    return fits, dl_pool(list(fits.values()))


def main():
    print("=" * 78)
    tag = f"{'队列':8s} {'n':>4s} {'β':>8s} {'se':>6s} {'p':>10s}"
    for score_agg, label_agg, drop, name in [
        ("win", "mode", False, "主口径：窗口均值 + 段级众数（全部受试者）"),
        ("seg", "mode", False, "敏感性 A：段均值 + 段级众数"),
        ("win", "mean", False, "敏感性 B：窗口均值 + 段级均值"),
        ("win", "mode", True,  "敏感性 C：剔除评分恒为 0 的受试者"),
    ]:
        fits, pool = run(score_agg, label_agg, drop)
        print(f"\n## {name}")
        print(tag)
        for k, f in fits.items():
            print(f"{k:8s} {f['n']:4d} {f['beta']:+8.3f} {f['se']:6.3f} {f['p']:10.2e}")
        print(f"{'合并':8s} {'':4s} {pool['beta']:+8.3f} {pool['se']:6.3f} {pool['p']:10.2e}"
              f"  95% CI [{pool['lo']:+.3f}, {pool['hi']:+.3f}]  Q={pool['Q']:.2f}  I²={pool['I2']:.1f}%")

    if "--save" in sys.argv:
        out = {}
        for score_agg, label_agg, drop, name in [
            ("win", "mode", False, "primary"),
            ("seg", "mode", False, "sens_seg"),
            ("win", "mean", False, "sens_meanlabel"),
            ("win", "mode", True, "sens_drop_grade0"),
        ]:
            fits, pool = run(score_agg, label_agg, drop)
            out[name] = dict(per_cohort=fits, pooled=pool)
        path = os.path.join(HERE, "results", "anchor.json")
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n已保存 {path}")


if __name__ == "__main__":
    main()
