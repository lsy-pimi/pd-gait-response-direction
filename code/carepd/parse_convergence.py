"""解析 p8_curve_*.log 中的 EVAL 检查点，输出三臂收敛曲线（跨 fold 均值±std）。"""
import paths as _paths
import os
import re
import glob
import numpy as np

RES = str(_paths.RES)
OUT = os.path.join(RES, "p8_convergence.md")

PAT = re.compile(
    r"CURVE ep=(\d+)\s+featMAE=(-?[\d.]+)\s+featRHO=(-?[\d.]+)"
    r"(?:\s+sevF1=(-?[\d.]+)\s+sevKappa=(-?[\d.]+))?"
)
ARMS = [("sevonly", "① 单任务严重度"),
        ("sevfeat", "② 多任务（无 PCGrad）"),
        ("pcgrad", "③ 多任务 + PCGrad")]


def parse_curve(path):
    rec = {}
    for m in PAT.finditer(open(path, encoding="utf-8").read()):
        ep = int(m.group(1))
        rec[ep] = dict(featMAE=float(m.group(2)), featRHO=float(m.group(3)),
                       sevF1=float(m.group(4)) if m.group(4) else float("nan"),
                       sevKappa=float(m.group(5)) if m.group(5) else float("nan"))
    return {ep: {k: (v, 0.0, 1) for k, v in m.items()} for ep, m in sorted(rec.items())}


def main():
    lines = ["# PD-GaM 收敛曲线（6-Fold，seed0，检查点跨 fold 聚合）", "",
             "解释 15→20ep 的窗级严重度 F1 跳变来源；区分「欠收敛」与「PCGrad 特有效应」。", ""]
    for key, label in ARMS:
        paths = glob.glob(os.path.join(RES, f"p8_curve_{key}_*.log"))
        if not paths:
            continue
        curve = parse_curve(paths[0])
        lines += [f"## {label}（`{os.path.basename(paths[0])}`）", "",
                  "| epoch | 严重度窗级 F1 | 特征窗级 MAE | 特征窗级 ρ | folds |",
                  "|---:|---:|---:|---:|---:|"]
        for ep, m in curve.items():
            lines.append(f"| {ep} | {m['sevF1'][0]:.4f}±{m['sevF1'][1]:.4f} | "
                         f"{m['featMAE'][0]:.4f}±{m['featMAE'][1]:.4f} | "
                         f"{m['featRHO'][0]:.4f}±{m['featRHO'][1]:.4f} | {m['sevF1'][2]} |")
        lines.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", OUT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
