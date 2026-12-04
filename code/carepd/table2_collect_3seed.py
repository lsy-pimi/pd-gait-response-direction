# -*- coding: utf-8 -*-
"""汇总表 II 全部可填格子的 3 种子均值±总体标准差。

可填格子 = 严重度 Acc(3队列×2协议) + 服药 Acc(BMCLab×2协议)
不可填 = 服药 Acc(PD-GaM/3DGait)，数据集无 ON/OFF 标签（med 恒为 -1），保留 —

数据来源：
  BMCLab rf/mixste/gaitformer : results/table1_3seed/{m}_{proto}_seed{s}.npz (metric_sev_acc, metric_med_acc)
  BMCLab enc                  : results/enc_only_3task_BMCLab_{proto}_seed{s}.npz
  BMCLab ours                 : p10/p11 + results/table1_3seed_logs/ours_loso_seed{1,2}.log
  BMCLab diffusegaitnet       : results/table2_3seed/diffusegaitnet_BMCLab_{proto}_seed{s}.npz
  PD-GaM/3DGait 外部基线/enc/diffusegaitnet : results/table2_3seed/{m}_{cohort}_{proto}_seed{s}.npz
  PD-GaM/3DGait ours 6fold    : p10_*_6fold50_sevfeat_seed{s}.log
  PD-GaM/3DGait ours loso     : p11_*_loso50_seed0.log + results/table2_3seed_logs/ours_{cohort}_loso_seed{1,2}.log

输出 results/table2_3seed/table2_final.json + markdown 表
"""
import os
import re
import ast
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T1 = os.path.join(RES, "table1_3seed")
T2 = os.path.join(RES, "table2_3seed")
LOG1 = os.path.join(RES, "table1_3seed_logs")
LOG2 = os.path.join(RES, "table2_3seed_logs")

COHORTS = ["BMCLab", "PD-GaM", "3DGait"]
PROTOS = ["6fold", "loso"]
METHODS = ["rf", "mixste", "gaitformer", "diffusegaitnet", "enc", "ours"]


def npz_val(path, key):
    if not os.path.isfile(path):
        return None
    z = np.load(path)
    return float(z[key]) if key in z.files else None


def parse_sev_acc(path):
    if not os.path.isfile(path):
        return None
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.findall(r"severity_window (\{[^}]*\})", txt)
    if not m:
        return None
    return float(ast.literal_eval(m[-1])["acc"])


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    a = np.array(vals, dtype=float)
    return f"{a.mean():.3f}±{a.std(ddof=0):.3f}"


def get_severity(method, cohort, proto):
    vals = []
    for seed in (0, 1, 2):
        v = None
        if cohort == "BMCLab" and method in ("rf", "mixste", "gaitformer"):
            v = npz_val(os.path.join(T1, f"{method}_{proto}_seed{seed}.npz"), "metric_sev_acc")
        elif cohort == "BMCLab" and method == "enc":
            v = npz_val(os.path.join(RES, f"enc_only_3task_BMCLab_{proto}_seed{seed}.npz"), "metric_sev_acc")
        elif method == "ours":
            if proto == "6fold":
                cmap = {"BMCLab": "p10_bmclab_6fold50_multitask_seed{}.log",
                        "PD-GaM": "p10_pdgam_6fold50_sevfeat_seed{}.log",
                        "3DGait": "p10_3dgait_6fold50_sevfeat_seed{}.log"}
                v = parse_sev_acc(os.path.join(RES, cmap[cohort].format(seed)))
            else:
                if cohort == "BMCLab":
                    p = (os.path.join(RES, "p11_bmclab_loso50_seed0.log") if seed == 0
                         else os.path.join(LOG1, f"ours_loso_seed{seed}.log"))
                else:
                    p = (os.path.join(RES, f"p11_{cohort.lower().replace('-','')}_loso50_seed0.log") if seed == 0
                         else os.path.join(LOG2, f"ours_{cohort}_loso_seed{seed}.log"))
                v = parse_sev_acc(p)
        else:
            v = npz_val(os.path.join(T2, f"{method}_{cohort}_{proto}_seed{seed}.npz"), "metric_sev_acc")
        vals.append(v)
    return vals


def get_medication(method, cohort, proto):
    if cohort != "BMCLab":
        return [None, None, None]
    vals = []
    for seed in (0, 1, 2):
        v = None
        if method in ("rf", "mixste", "gaitformer"):
            v = npz_val(os.path.join(T1, f"{method}_{proto}_seed{seed}.npz"), "metric_med_acc")
        elif method == "enc":
            v = npz_val(os.path.join(RES, f"enc_only_3task_BMCLab_{proto}_seed{seed}.npz"), "metric_med_acc")
        elif method == "ours":
            if proto == "6fold":
                txt = open(os.path.join(RES, f"p10_bmclab_6fold50_multitask_seed{seed}.log"), encoding="utf-8", errors="replace").read()
            else:
                p = (os.path.join(RES, "p11_bmclab_loso50_seed0.log") if seed == 0
                     else os.path.join(LOG1, f"ours_loso_seed{seed}.log"))
                txt = open(p, encoding="utf-8", errors="replace").read()
            m = re.findall(r"medication_window (\{[^}]*\})", txt)
            v = float(ast.literal_eval(m[-1])["acc"]) if m else None
        elif method == "diffusegaitnet":
            v = npz_val(os.path.join(T2, f"diffusegaitnet_BMCLab_{proto}_seed{seed}.npz"), "metric_med_acc")
        vals.append(v)
    return vals


def main():
    final = {}
    print("\n| 协议 | 方法 | sev BMCLab | sev PD-GaM | sev 3DGait | med BMCLab | med PD-GaM | med 3DGait |")
    print("|---|---|---|---|---|---|---|---|")
    for proto in PROTOS:
        for method in METHODS:
            row = {}
            for cohort in COHORTS:
                sv = get_severity(method, cohort, proto)
                mv = get_medication(method, cohort, proto)
                row[f"sev_{cohort}"] = {"seeds": sv, "display": fmt(sv)}
                row[f"med_{cohort}"] = {"seeds": mv, "display": fmt(mv)}
            cells = [row[f"sev_{c}"]["display"] for c in COHORTS] + [row[f"med_{c}"]["display"] for c in COHORTS]
            print(f"| {proto} | {method} | " + " | ".join(cells) + " |")
            final[f"{method}_{proto}"] = row
    os.makedirs(T2, exist_ok=True)
    with open(os.path.join(T2, "table2_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("\nSaved table2_final.json")


if __name__ == "__main__":
    main()
