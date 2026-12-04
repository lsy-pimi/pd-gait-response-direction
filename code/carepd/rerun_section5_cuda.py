# -*- coding: utf-8 -*-
"""第5节关键实验 CUDA 重跑编排器。

目标：为正文manucript-3 表 I / 表 II 重新生成 3 种子（均值±标准差）数字。
统一预算：50 epochs，严格协议（条件只用训练受试者），窗级指标。
设备：CUDA（需 anaconda python，torch 2.6+cu124）。

用法：
  PYTHONUNBUFFERED=1 python rerun_section5_cuda.py --group ours
  PYTHONUNBUFFERED=1 python rerun_section5_cuda.py --group enc
  PYTHONUNBUFFERED=1 python rerun_section5_cuda.py --group baselines
"""
import paths as _paths
import os
import sys
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
OUT = os.path.join(HERE, "results", "cuda_rerun")
os.makedirs(OUT, exist_ok=True)


def sh(script, args, tag):
    log = os.path.join(OUT, tag + ".log")
    cmd = [PY, "-u", os.path.join(HERE, script)] + args
    print("=" * 70, flush=True)
    print("[RUN]", tag, " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[DONE] {tag} exit={p.returncode} {time.time()-t0:.0f}s", flush=True)
    with open(log, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    for line in txt.splitlines():
        if any(k in line for k in ("=== ", "Acc/F1", "RESULT", "F1", "window", "saved")):
            print("   ", line, flush=True)
    return p.returncode


GROUPS = {
    # Table I: Ours 三任务，6fold + LOSO，3 种子
    "ours": [
        ("train_p1.py", ["--cohorts", "BMCLab", "--folds", "6fold", "--epochs", "50",
                         "--seed", str(s)], f"ours_bm_6fold_s{s}") for s in (0, 1, 2)
    ] + [
        ("train_p1.py", ["--cohorts", "BMCLab", "--folds", "loso", "--epochs", "50",
                         "--seed", str(s)], f"ours_bm_loso_s{s}") for s in (0, 1, 2)
    ] + [
        # Table II: 另两个队列的 Ours（severity+feature，两任务）；6fold + LOSO
        ("train_p1.py", ["--cohorts", "PD-GaM", "--folds", "6fold", "--epochs", "50",
                         "--w-med", "0", "--seed", "0"], "ours_pdgam_6fold_s0"),
        ("train_p1.py", ["--cohorts", "3DGait", "--folds", "6fold", "--epochs", "50",
                         "--w-med", "0", "--seed", "0"], "ours_3dgait_6fold_s0"),
        ("train_p1.py", ["--cohorts", "PD-GaM", "--folds", "loso", "--epochs", "50",
                         "--w-med", "0", "--seed", "0"], "ours_pdgam_loso_s0"),
        ("train_p1.py", ["--cohorts", "3DGait", "--folds", "loso", "--epochs", "50",
                         "--w-med", "0", "--seed", "0"], "ours_3dgait_loso_s0"),
    ],
    # Table I: 同架构去扩散（干净对照），6fold + LOSO，3 种子
    "enc": [
        ("baseline_enc_only_3task.py", ["--epochs", "50", "--seed", str(s),
                                        "--jobs", "BMCLab|6fold"],
         f"enc_bm_6fold_s{s}") for s in (0, 1, 2)
    ] + [
        ("baseline_enc_only_3task.py", ["--epochs", "50", "--seed", str(s),
                                        "--jobs", "BMCLab|loso"],
         f"enc_bm_loso_s{s}") for s in (0, 1, 2)
    ],
    # Table I/II: 外部基线（RF 为 CPU sklearn；MixSTE / GaitForeMer 用 CUDA）
    "baselines": [
        ("baselines_classical.py", [], "base_rf_all"),
        ("baseline_mixste.py", [], "base_mixste_all"),
        ("baseline_gaitformer.py", ["--jobs", "BMCLab|6fold", "PD-GaM|6fold",
                                    "3DGait|6fold", "BMCLab|loso"], "base_gaitformer_all"),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS) + ["all"], required=True)
    args = ap.parse_args()
    groups = list(GROUPS) if args.group == "all" else [args.group]
    for g in groups:
        for script, a, tag in GROUPS[g]:
            sh(script, a, tag)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
