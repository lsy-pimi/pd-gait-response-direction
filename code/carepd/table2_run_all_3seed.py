# -*- coding: utf-8 -*-
"""表 II 全部 3 种子补跑编排（顺序执行，避免抢卡）。

复用已有 3 种子数据：
  - BMCLab 外部基线 rf/mixste/gaitformer + enc + ours：已在表 I 阶段算好（collect 时直接读）
  - Ours 三队列 6fold：p10 日志三种子
  - Ours BMCLab LOSO：p11 + 新 seed1/2；PD-GaM/3DGait LOSO 需补 seed1/2

需要新跑：
  - PD-GaM / 3DGait：rf/mixste/gaitformer/enc/diffusegaitnet × (6fold,loso) × seed0/1/2
  - DiffuseGaitNet BMCLab × (6fold,loso) × seed0/1/2
  - Ours PD-GaM/3DGait LOSO seed1/2（train_p1.py）
"""
import paths as _paths
import os
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "table2_3seed")
LOGDIR = os.path.join(RES, "table2_3seed_logs")
os.makedirs(LOGDIR, exist_ok=True)

jobs = []

# 外部基线 + enc：PD-GaM / 3DGait（服药无标签，仅严重度）
for method in ("rf", "mixste", "gaitformer", "enc", "diffusegaitnet"):
    for cohort in ("PD-GaM", "3DGait"):
        for proto in ("6fold", "loso"):
            for seed in (0, 1, 2):
                tag = f"{method}_{cohort}_{proto}_seed{seed}"
                out = os.path.join(OUT, f"{method}_{cohort}_{proto}_seed{seed}.npz")
                cmd = [PY, "-u", os.path.join(HERE, "table2_baselines_3seed.py"),
                       "--method", method, "--cohort", cohort, "--protocol", proto, "--seed", str(seed)]
                jobs.append((tag, cmd, lambda p=out: os.path.isfile(p)))

# DiffuseGaitNet BMCLab（二分类口径，表 I 的 3task 版不可复用）
for proto in ("6fold", "loso"):
    for seed in (0, 1, 2):
        tag = f"diffusegaitnet_BMCLab_{proto}_seed{seed}"
        out = os.path.join(OUT, f"diffusegaitnet_BMCLab_{proto}_seed{seed}.npz")
        cmd = [PY, "-u", os.path.join(HERE, "table2_baselines_3seed.py"),
               "--method", "diffusegaitnet", "--cohort", "BMCLab", "--protocol", proto, "--seed", str(seed)]
        jobs.append((tag, cmd, lambda p=out: os.path.isfile(p)))

# Ours PD-GaM / 3DGait LOSO seed1/2（seed0 已有 p11）
for cohort in ("PD-GaM", "3DGait"):
    for seed in (1, 2):
        tag = f"ours_{cohort}_loso_seed{seed}"
        log = os.path.join(LOGDIR, tag + ".log")
        cmd = [PY, "-u", os.path.join(HERE, "train_p1.py"),
               "--cohorts", cohort, "--folds", "loso", "--epochs", "50", "--seed", str(seed)]
        jobs.append((tag, cmd, lambda p=log: os.path.isfile(p) and "features_window" in open(p, encoding="utf-8", errors="replace").read()))

print(f"TOTAL JOBS {len(jobs)}", flush=True)
for tag, cmd, done in jobs:
    if done():
        print(f"[SKIP] {tag}", flush=True)
        continue
    log = os.path.join(LOGDIR, tag + ".log")
    print(f"[RUN ] {tag} -> {log}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[DONE] {tag} exit={p.returncode} {time.time()-t0:.0f}s", flush=True)
    if p.returncode != 0:
        print(f"[WARN] {tag} failed, see {log}", flush=True)
print("ALL DONE", flush=True)
