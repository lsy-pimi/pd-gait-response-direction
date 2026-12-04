# -*- coding: utf-8 -*-
"""汇总表 III 已测行的 3 种子均值±pstdev，并重算 Δ/σ。

已测行（表格 0-based row）：
  R1  BMCLab 完整三任务参照 (50ep)      = p10_bmclab_6fold50_multitask_seed{0,1,2}
  R2  BMCLab 仅严重度 (50ep)            = p10_bmclab_6fold50_sevonly_seed0 + table3_seeds/sevonly_seed{1,2}
  R3  BMCLab 仅服药 (50ep)              = p10_bmclab_6fold50_medonly_seed0 + table3_seeds/medonly_seed{1,2}
  R4  BMCLab 仅特征 (50ep)              = p10_bmclab_6fold50_featonly_seed0 + table3_seeds/featonly_seed{1,2}
  R5  BMCLab 严重度+特征 (50ep)         = p12_bmclab_6fold50_sevfeat_seed{0,1,2}
  R7  PD-GaM 严重度+特征参照 (15ep)     = p7_pdgam_6fold_sevfeat_nopcgrad_seed{0,1,2}
  R8  PD-GaM 仅严重度 (15ep)            = p7_pdgam_6fold_sevonly_seed{0,1,2}
  R9  PD-GaM 严重度+特征+梯度手术 (15ep)= p5_pdgam_6fold_pcgrad_seed{0,1,2}
  R16 BMCLab p_uncond=0 (20ep)          = p3_bmclab_6fold_puncond10 + table3_seeds/puncond0_seed{1,2}
  R17 BMCLab p_uncond=1 (20ep)          = p3_bmclab_6fold_puncond05 + table3_seeds/puncond1_seed{1,2}

注：p_uncond=0 的权威 seed0 用 p3_bmclab_6fold_puncond10.log (p_uncond=1.0 是强制缺失?)，
    实际 p_uncond=0 对应 puncond10? 需要核对。从 p3 日志：puncond05 sev 0.989, puncond10 sev 0.992。
    表内 R16(p=0) sev 0.975、R17(p=1) sev 0.992 —— R17 对应 puncond10 (0.992)，
    R16 对应哪个？0.975 不在 p3 日志中 → 另有来源，需查。
"""
import os
import re
import ast
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T3 = os.path.join(RES, "table3_seeds")


def parse(path, keys):
    if not os.path.isfile(path):
        return None
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for key in keys:
        m = re.findall(key + r" (\{[^}]*\})", txt)
        if not m:
            return None
        out.update(ast.literal_eval(m[-1]))
    return out


def metrics(r):
    if r is None:
        return None
    return {
        "sev_f1": r.get("f1") if "severity_window" in r else None,
    }


def get_metric(path, task, field):
    r = parse(path, [f"{task}_window"])
    return r.get(field) if r else None


def collect(files, task, field):
    vals = []
    for f in files:
        v = get_metric(os.path.join(RES, f), task, field)
        if v is not None:
            vals.append(v)
    return vals


def fmt(vals):
    if not vals:
        return "—", None, None
    a = np.array(vals, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.3f}", float(a[0]), None
    m, s = float(a.mean()), float(a.std(ddof=0))
    return f"{m:.3f}±{s:.3f}", m, s


def main():
    rows = {}
    # R1: BM multitask ref
    rows[1] = {"sev_f1": collect([f"p10_bmclab_6fold50_multitask_seed{s}.log" for s in range(3)], "severity", "f1"),
               "med_f1": collect([f"p10_bmclab_6fold50_multitask_seed{s}.log" for s in range(3)], "medication", "f1"),
               "feat_rho": collect([f"p10_bmclab_6fold50_multitask_seed{s}.log" for s in range(3)], "features", "rho")}
    # R2-4: BM ablations seed0 authoritative + seed1/2 new
    for ri, (name, task, field) in {
        2: ("sevonly", "severity", "f1"),
        3: ("medonly", "medication", "f1"),
        4: ("featonly", "features", "rho"),
    }.items():
        files = [f"p10_bmclab_6fold50_{name}_seed0.log"] + [f"table3_seeds/{name}_seed{s}.log" for s in (1, 2)]
        rows[ri] = {("sev_f1" if ri == 2 else "med_f1" if ri == 3 else "feat_rho"): collect(files, task, field)}
    # R5: BM sevfeat
    rows[5] = {"sev_f1": collect([f"p12_bmclab_6fold50_sevfeat_seed{s}.log" for s in range(3)], "severity", "f1"),
               "feat_rho": collect([f"p12_bmclab_6fold50_sevfeat_seed{s}.log" for s in range(3)], "features", "rho")}
    # R7-9: PD-GaM 15ep
    rows[7] = {"sev_f1": collect([f"p7_pdgam_6fold_sevfeat_nopcgrad_seed{s}.log" for s in range(3)], "severity", "f1"),
               "feat_rho": collect([f"p7_pdgam_6fold_sevfeat_nopcgrad_seed{s}.log" for s in range(3)], "features", "rho")}
    rows[8] = {"sev_f1": collect([f"p7_pdgam_6fold_sevonly_seed{s}.log" for s in range(3)], "severity", "f1")}
    rows[9] = {"sev_f1": collect([f"p5_pdgam_6fold_pcgrad_seed{s}.log" for s in range(3)], "severity", "f1"),
               "feat_rho": collect([f"p5_pdgam_6fold_pcgrad_seed{s}.log" for s in range(3)], "features", "rho")}
    # R16-17: p_uncond
    rows[16] = {"sev_f1": collect(["p2_bmclab_6fold_fixed_eval.log"] + [f"table3_seeds/puncond0_seed{s}.log" for s in (1, 2)], "severity", "f1"),
                "med_f1": collect(["p2_bmclab_6fold_fixed_eval.log"] + [f"table3_seeds/puncond0_seed{s}.log" for s in (1, 2)], "medication", "f1")}
    rows[17] = {"sev_f1": collect(["p3_bmclab_6fold_puncond10.log"] + [f"table3_seeds/puncond1_seed{s}.log" for s in (1, 2)], "severity", "f1"),
                "med_f1": collect(["p3_bmclab_6fold_puncond10.log"] + [f"table3_seeds/puncond1_seed{s}.log" for s in (1, 2)], "medication", "f1")}

    out = {}
    for ri, d in rows.items():
        out[ri] = {}
        for k, vals in d.items():
            disp, mean, sd = fmt(vals)
            out[ri][k] = {"display": disp, "mean": mean, "sd": sd, "n": len(vals)}
            print(f"R{ri:2d} {k:10s}: {disp:14s} n={len(vals)}")

    # Δ vs 参照: R2 vs R1 sev; R3 vs R1 med; R4 vs R1 rho; R5 vs R1 (sev,rho)
    #            R8 vs R7 sev; R9 vs R7 (sev,rho)
    def delta(row_i, ref_i, key):
        cur = out[row_i][key]; ref = out[ref_i][key]
        if cur["mean"] is None or ref["mean"] is None:
            return "—"
        d = cur["mean"] - ref["mean"]
        sig = f"（{d/ref['sd']:+.1f}σ）" if ref["sd"] else ""
        return f"{d:+.3f}{sig}"
    delta_map = {
        2: ("ΔF1 " + delta(2, 1, "sev_f1")),
        3: ("ΔF1 " + delta(3, 1, "med_f1")),
        4: ("Δρ " + delta(4, 1, "feat_rho")),
        5: ("ΔF1 " + delta(5, 1, "sev_f1") + " Δρ " + delta(5, 1, "feat_rho")),
        8: ("ΔF1 " + delta(8, 7, "sev_f1")),
        9: ("ΔF1 " + delta(9, 7, "sev_f1") + " Δρ " + delta(9, 7, "feat_rho")),
    }
    print("\n=== Δ ===")
    for ri, s in delta_map.items():
        print(f"R{ri}: {s}")
    out["delta"] = delta_map

    with open(os.path.join(RES, "table3_final.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSaved table3_final.json")


if __name__ == "__main__":
    main()
