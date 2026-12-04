# -*- coding: utf-8 -*-
"""表 I 全部 3 种子补跑编排：顺序执行，避免抢卡。

覆盖：
  - 外部基线 RF / MixSTE / GaitForeMer × (6fold, loso) × seed{0,1,2} 的 8 指标
  - 同架构去扩散 LOSO seed1/2（seed0 已有）
  - Ours LOSO seed1/2（seed0 已有 p11；6fold 三种子 p10 已有）

已完成的自动跳过（按 npz 文件存在 / 日志含 severity_window 判断）。
"""
import paths as _paths
import os
import re
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
RES = os.path.join(HERE, "results")
T1 = os.path.join(RES, "table1_3seed")
RR = os.path.join(RES, "cuda_rerun")
LOGDIR = os.path.join(RES, "table1_3seed_logs")
os.makedirs(LOGDIR, exist_ok=True)

jobs = []  # (tag, cmd, done_check)

# 外部基线：RF / MixSTE / GaitForeMer
for method in ("rf", "mixste", "gaitformer"):
    for proto in ("6fold", "loso"):
        for seed in (0, 1, 2):
            tag = f"{method}_{proto}_seed{seed}"
            out = os.path.join(T1, f"{method}_{proto}_seed{seed}.npz")
            cmd = [PY, "-u", os.path.join(HERE, "table1_baselines_3seed.py"),
                   "--method", method, "--protocol", proto, "--seed", str(seed)]
            jobs.append((tag, cmd, lambda p=out: os.path.isfile(p)))

# 同架构去扩散 LOSO seed1/2（seed0 已有 npz）
for seed in (1, 2):
    tag = f"enc_loso_seed{seed}"
    out = os.path.join(RES, f"enc_only_3task_BMCLab_loso_seed{seed}.npz")
    cmd = [PY, "-u", os.path.join(HERE, "baseline_enc_only_3task.py"),
           "--epochs", "50", "--seed", str(seed), "--jobs", "BMCLab|loso"]
    jobs.append((tag, cmd, lambda p=out: os.path.isfile(p)))

# Ours LOSO seed1/2（seed0 用 p11 权威值；6fold 三种子用 p10）
for seed in (1, 2):
    tag = f"ours_loso_seed{seed}"
    log = os.path.join(LOGDIR, f"ours_bmclab_loso50_seed{seed}.log")
    cmd = [PY, "-u", os.path.join(HERE, "train_p1.py"),
           "--cohorts", "BMCLab", "--folds", "loso", "--epochs", "50", "--seed", str(seed)]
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
