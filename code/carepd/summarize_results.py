"""汇总各消融日志为 Markdown 表格（BMCLab / PD-GaM / 3DGait 分开）。"""
import paths as _paths
import os
import re
import glob
import numpy as np

RES = str(_paths.RES)
OUT = os.path.join(RES, "p1_summary.md")

TASKS = {
    "severity": ("acc", "f1", "kappa"),
    "severity_window": ("acc", "f1", "kappa"),
    "medication": ("acc", "f1", "kappa"),
    "medication_window": ("acc", "f1", "kappa"),
    "features": ("mae", "rho"),
    "features_window": ("mae", "rho"),
}


def parse(path):
    text = open(path, encoding="utf-8").read()
    res = {"file": os.path.basename(path)}
    for task, keys in TASKS.items():
        m = re.search(rf"^{task}\s+(\{{[^}}]+\}})", text, flags=re.M)
        if m:
            d = eval(m.group(1))
            for k in keys:
                res[f"{task}_{k}"] = d.get(k, float("nan"))
    return res


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def section(name, pattern, prefix, cols):
    rows = [parse(p) for p in sorted(glob.glob(os.path.join(RES, pattern)))]
    if not rows:
        return []
    lines = [f"## {name}", "",
             "| 配置 | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for r in rows:
        vals = [r.get(k) for k, _ in cols]
        cfg = r["file"].replace(prefix, "").replace(".log", "")
        lines.append("| " + cfg + " | " + " | ".join(fmt(v) for v in vals) + " |")
    return lines + [""]


def seed_section(name, pattern, cols):
    """按配置分组，把多个 seed 聚合成 均值±标准差。"""
    rows = [parse(p) for p in sorted(glob.glob(os.path.join(RES, pattern)))]
    if not rows:
        return []
    groups = {}
    for r in rows:
        cfg = re.sub(r"_seed\d+$", "", os.path.basename(r["file"]).replace(".log", ""))
        groups.setdefault(cfg, []).append(r)

    lines = [f"## {name}", "",
             "| 配置 | seeds | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---:|" + "|".join(["---:"] * len(cols)) + "|"]
    for cfg, rs in groups.items():
        agg = []
        for k, _ in cols:
            vs = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            vs = vs[~np.isnan(vs)]
            agg.append(f"{np.mean(vs):.3f}±{np.std(vs):.3f}" if len(vs) else "-")
        lines.append(f"| {cfg} | {len(rs)} | " + " | ".join(agg) + " |")
    return lines + [""]


def main():
    c = [(f"severity_{k}", f"严重度 {k}") for k in ("acc", "f1", "kappa")]
    c += [(f"medication_{k}", f"服药 {k}") for k in ("acc", "f1", "kappa")]
    c += [(f"features_{k}", f"特征 {k}") for k in ("mae", "rho")]
    cw = [(f"severity_window_{k}", f"严重度窗级 {k}") for k in ("acc", "f1", "kappa")]
    cw += [(f"medication_window_{k}", f"服药窗级 {k}") for k in ("acc", "f1", "kappa")]

    lines = ["# 结果汇总", ""]
    lines += section("BMCLab（旧口径，服药不可信）", "p1_bmclab_*.log", "p1_bmclab_6fold_", c)
    lines += section("BMCLab（修复评估口径）", "p2_bmclab_*.log", "p2_bmclab_6fold_", c + cw)
    lines += section("PD-GaM（含 score 3 四分类）", "p1_pdgam_*.log", "p1_pdgam_6fold_", c)
    lines += section("3DGait（PCGrad 交叉验证）", "p2_3dgait_*.log", "p2_3dgait_6fold_", c + cw)
    lines += section("条件分布对齐（p_uncond 复核）", "p3_bmclab_*.log", "p3_bmclab_6fold_", c + cw)
    lines += section("LOSO 跨受试者评估（12ep，与 6-Fold 20ep 不可比）", "p4_*.log", "p4_", c + cw)
    lines += seed_section("统一 15 epochs × 3 seeds（6-Fold）", "p5_*.log", c + cw)
    lines += seed_section("统一 15 epochs × 单 seed（LOSO）", "p6_*.log", c + cw)
    lines += seed_section("收敛协议 50ep（P1 主表重跑）", "p10_*.log", c + cw)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", OUT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
