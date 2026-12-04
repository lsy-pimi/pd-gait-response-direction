# -*- coding: utf-8 -*-
"""汇总表 I 全部方法 × 协议 × 8 指标的 3 种子均值±总体标准差。

来源：
  Ours 6fold  : results/p10_bmclab_6fold50_multitask_seed{0,1,2}.log
  Ours loso   : results/p11_bmclab_loso50_seed0.log + results/table1_3seed_logs/ours_bmclab_loso50_seed{1,2}.log
  enc 6fold   : results/enc_only_3task_BMCLab_6fold_seed{0,1,2}.npz
  enc loso    : results/enc_only_3task_BMCLab_loso_seed{0,1,2}.npz
  RF/MixSTE/GaitForeMer : results/table1_3seed/{method}_{proto}_seed{0,1,2}.npz

输出：results/table1_3seed/table1_final.json + 控制台 markdown 表。
"""
import os
import re
import ast
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T1 = os.path.join(RES, "table1_3seed")
LOGDIR = os.path.join(RES, "table1_3seed_logs")

METRICS = ["sev_acc", "sev_f1", "sev_kappa",
           "med_acc", "med_f1", "med_kappa", "feat_mae", "feat_rho"]


def from_npz(path):
    z = np.load(path)
    return {m: float(z[f"metric_{m}"]) for m in METRICS}


def parse_train_log(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    pats = {
        "sev_acc": r"severity_window (\{[^}]*\})",
        "med_acc": r"medication_window (\{[^}]*\})",
        "feat_mae": r"features_window (\{[^}]*\})",
    }
    for key, pat in pats.items():
        m = re.findall(pat, txt)
        if not m:
            return None
        d = ast.literal_eval(m[-1])
        if key == "sev_acc":
            out.update(sev_acc=d["acc"], sev_f1=d["f1"], sev_kappa=d["kappa"])
        elif key == "med_acc":
            out.update(med_acc=d["acc"], med_f1=d["f1"], med_kappa=d["kappa"])
        else:
            out.update(feat_mae=d["mae"], feat_rho=d["rho"])
    return out if len(out) == 8 else None


def mean_std(rows):
    """返回 {m: (mean, pstdev)}；缺失种子按实际可用数量平均。"""
    out = {}
    for m in METRICS:
        vals = np.array([r[m] for r in rows if r is not None and m in r], dtype=float)
        out[m] = (float(vals.mean()), float(vals.std(ddof=0))) if len(vals) else (None, None)
    return out


def fmt(v, s):
    return "—" if v is None else f"{v:.3f}±{s:.3f}"


def main():
    data = {}

    # ---- Ours ----
    for proto in ("6fold", "loso"):
        rows = []
        for seed in (0, 1, 2):
            if proto == "6fold":
                p = os.path.join(RES, f"p10_bmclab_6fold50_multitask_seed{seed}.log")
            else:
                p = (os.path.join(RES, "p11_bmclab_loso50_seed0.log") if seed == 0
                     else os.path.join(LOGDIR, f"ours_loso_seed{seed}.log"))
            rows.append(parse_train_log(p) if os.path.isfile(p) else None)
        data[("ours", proto)] = rows

    # ---- enc ----
    for proto in ("6fold", "loso"):
        rows = []
        for seed in (0, 1, 2):
            p = os.path.join(RES, f"enc_only_3task_BMCLab_{proto}_seed{seed}.npz")
            rows.append(from_npz(p) if os.path.isfile(p) else None)
        data[("enc", proto)] = rows

    # ---- 外部基线 ----
    for method in ("rf", "mixste", "gaitformer"):
        for proto in ("6fold", "loso"):
            rows = []
            for seed in (0, 1, 2):
                p = os.path.join(T1, f"{method}_{proto}_seed{seed}.npz")
                rows.append(from_npz(p) if os.path.isfile(p) else None)
            data[(method, proto)] = rows

    final = {}
    print("\n| 协议 | 方法 | " + " | ".join(METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for (method, proto), rows in data.items():
        ms = mean_std(rows)
        final[f"{method}_{proto}"] = {
            "n_seeds": sum(1 for r in rows if r is not None),
            "seeds": rows,
            "mean_std": ms,
            "display": {m: fmt(*ms[m]) for m in METRICS},
        }
        disp = " | ".join(fmt(*ms[m]) for m in METRICS)
        print(f"| {proto} | {method} | {disp} |")

    os.makedirs(T1, exist_ok=True)
    with open(os.path.join(T1, "table1_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("\nSaved table1_final.json")


if __name__ == "__main__":
    main()
