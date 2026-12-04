# -*- coding: utf-8 -*-
"""表 II：只用现有数据填表（不补跑）。每格按可用种子数格式化：
  >=2 种子 -> mean±pstdev；1 种子 -> 单值；0 -> —

来源优先级：
  BMCLab rf/mixste/gaitformer : table1_3seed/{m}_{proto}_seed{s}.npz (3 种子)
  BMCLab enc                  : enc_only_3task_BMCLab_{proto}_seed{s}.npz (3 种子)
  BMCLab ours                 : p10 三种子 / p11+新 seed1,2 (3 种子)
  PD-GaM/3DGait rf            : table2_3seed/rf_{cohort}_{proto}_seed{s}.npz (3 种子，已跑完)
  PD-GaM 6fold mixste         : table2_3seed/mixste_PD-GaM_6fold_seed{0,1}.npz (2 种子)
  其他外部基线单种子           : 历史日志
  DiffuseGaitNet              : baseline_diffusegaitnet*.log (二分类口径，单种子)
  ours PD-GaM/3DGait          : p10 三种子(6fold) / p11 单种子(loso)

服药 PD-GaM/3DGait：数据集无标签，恒为 —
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

COHORTS = ["BMCLab", "PD-GaM", "3DGait"]
PROTOS = ["6fold", "loso"]


def npz_val(path, key="metric_sev_acc"):
    if not os.path.isfile(path):
        return None
    z = np.load(path)
    return float(z[key]) if key in z.files else None


def parse_log_acc(path, pattern):
    if not os.path.isfile(path):
        return None
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.findall(pattern, txt)
    return float(m[-1]) if m else None


def sev_acc_ours(cohort, proto, seed):
    if proto == "6fold":
        cmap = {"BMCLab": "p10_bmclab_6fold50_multitask_seed{}.log",
                "PD-GaM": "p10_pdgam_6fold50_sevfeat_seed{}.log",
                "3DGait": "p10_3dgait_6fold50_sevfeat_seed{}.log"}
        p = os.path.join(RES, cmap[cohort].format(seed))
    else:
        if cohort == "BMCLab":
            p = (os.path.join(RES, "p11_bmclab_loso50_seed0.log") if seed == 0
                 else os.path.join(LOG1, f"ours_loso_seed{seed}.log"))
        else:
            p = os.path.join(RES, f"p11_{cohort.lower().replace('-','')}_loso50_seed0.log")
    if not os.path.isfile(p):
        return None
    m = re.findall(r"severity_window (\{[^}]*\})", open(p, encoding="utf-8", errors="replace").read())
    return float(ast.literal_eval(m[-1])["acc"]) if m else None


def med_acc_ours(proto, seed):
    if proto == "6fold":
        p = os.path.join(RES, f"p10_bmclab_6fold50_multitask_seed{seed}.log")
    else:
        p = (os.path.join(RES, "p11_bmclab_loso50_seed0.log") if seed == 0
             else os.path.join(LOG1, f"ours_loso_seed{seed}.log"))
    if not os.path.isfile(p):
        return None
    m = re.findall(r"medication_window (\{[^}]*\})", open(p, encoding='utf-8', errors='replace').read())
    return float(ast.literal_eval(m[-1])["acc"]) if m else None


def get_severity(method, cohort, proto):
    vals = []
    for seed in (0, 1, 2):
        v = None
        if cohort == "BMCLab" and method in ("rf", "mixste", "gaitformer"):
            v = npz_val(os.path.join(T1, f"{method}_{proto}_seed{seed}.npz"))
        elif cohort == "BMCLab" and method == "enc":
            v = npz_val(os.path.join(RES, f"enc_only_3task_BMCLab_{proto}_seed{seed}.npz"))
        elif cohort == "BMCLab" and method == "diffusegaitnet":
            if seed == 0:
                p = os.path.join(RES, "baseline_diffusegaitnet.log" if proto == "6fold" else "baseline_diffusegaitnet_rest.log")
                v = parse_log_acc(p, rf"BMCLab\s+{proto}\s+DiffuseGaitNet\(strict,binary\).*?Acc ([0-9.]+)")
        elif method == "ours":
            v = sev_acc_ours(cohort, proto, seed)
        elif method == "rf":
            v = npz_val(os.path.join(T2, f"rf_{cohort}_{proto}_seed{seed}.npz"))
            if v is None and seed == 0:
                v = parse_log_acc(os.path.join(RES, "baselines_classical.log"),
                                  rf"{cohort}\s+{proto}\s+rf\s+sev win Acc ([0-9.]+)")
        elif method == "mixste":
            v = npz_val(os.path.join(T2, f"mixste_{cohort}_{proto}_seed{seed}.npz"))
            if v is None and seed == 0 and cohort != "BMCLab":
                v = parse_log_acc(os.path.join(RES, "base_mixste_all.log"),
                                  rf"{cohort}\s+{proto}\s+sev MixSTE sev win F1 [0-9.]+ acc ([0-9.]+)")
        elif method == "gaitformer":
            if seed == 0 and cohort != "BMCLab":
                v = parse_log_acc(os.path.join(RES, "cuda_rerun", "base_gaitformer_all.log"),
                                  rf"RESULT {cohort} {proto} sev win F1 [0-9.]+ acc ([0-9.]+)")
        elif method == "diffusegaitnet":
            if seed == 0 and cohort != "BMCLab" and proto == "6fold":
                v = parse_log_acc(os.path.join(RES, "baseline_diffusegaitnet_rest.log"),
                                  rf"{cohort}\s+6fold\s+DiffuseGaitNet\(strict,binary\).*?Acc ([0-9.]+)")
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
            v = med_acc_ours(proto, seed)
        vals.append(v)
    return vals


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—", 0
    a = np.array(vals, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.3f}", 1
    return f"{a.mean():.3f}±{a.std(ddof=0):.3f}", len(a)


def main():
    final = {}
    print("\n| 协议 | 方法 | sev B | sev P | sev 3 | med B | med P | med 3 |")
    print("|---|---|---|---|---|---|---|---|")
    for proto in PROTOS:
        for method in ("rf", "mixste", "gaitformer", "diffusegaitnet", "enc", "ours"):
            row = {}
            cells = []
            for cohort in COHORTS:
                sv = get_severity(method, cohort, proto)
                mv = get_medication(method, cohort, proto)
                sd, sn = fmt(sv); md, mn = fmt(mv)
                row[f"sev_{cohort}"] = {"seeds": sv, "display": sd, "n": sn}
                row[f"med_{cohort}"] = {"seeds": mv, "display": md, "n": mn}
                cells.append(sd)
            cells += [row[f"med_{c}"]["display"] for c in COHORTS]
            print(f"| {proto} | {method} | " + " | ".join(cells) + " |")
            final[f"{method}_{proto}"] = row
    os.makedirs(T2, exist_ok=True)
    with open(os.path.join(T2, "table2_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("\nSaved table2_final.json")


if __name__ == "__main__":
    main()
