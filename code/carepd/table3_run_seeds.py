# -*- coding: utf-8 -*-
"""表 III 已测行补 seed1/2（顺序执行，避免抢卡）。

配置（与 seed0 权威日志完全一致的 train_p1.py 参数）：
  A 仅严重度 : BMCLab 6fold 50ep --w-sev 1 --w-med 0 --w-feat 0
  A 仅服药   : BMCLab 6fold 50ep --w-sev 0 --w-med 1 --w-feat 0
  A 仅特征   : BMCLab 6fold 50ep --w-sev 0 --w-med 0 --w-feat 0.5
  B p_uncond=0: BMCLab 6fold 20ep --p-uncond 0.0（三任务默认权重）
  B p_uncond=1: BMCLab 6fold 20ep --p-uncond 1.0

seed0 已有：p10_bmclab_6fold50_{sevonly,medonly,featonly}_seed0.log
           p3_bmclab_6fold_puncond{05,10}.log
仅跑 seed1/2 共 10 个任务。
"""
import paths as _paths
import os
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
RES = os.path.join(HERE, "results")
LOGDIR = os.path.join(RES, "table3_seeds")
os.makedirs(LOGDIR, exist_ok=True)

CONFIGS = [
    ("sevonly",   ["--cohorts","BMCLab","--folds","6fold","--epochs","50","--w-sev","1","--w-med","0","--w-feat","0"]),
    ("medonly",   ["--cohorts","BMCLab","--folds","6fold","--epochs","50","--w-sev","0","--w-med","1","--w-feat","0"]),
    ("featonly",  ["--cohorts","BMCLab","--folds","6fold","--epochs","50","--w-sev","0","--w-med","0","--w-feat","0.5"]),
    ("puncond0",  ["--cohorts","BMCLab","--folds","6fold","--epochs","20","--p-uncond","0.0"]),
    ("puncond1",  ["--cohorts","BMCLab","--folds","6fold","--epochs","20","--p-uncond","1.0"]),
]

jobs = []
for name, args in CONFIGS:
    for seed in (1, 2):
        tag = f"{name}_seed{seed}"
        log = os.path.join(LOGDIR, tag + ".log")
        cmd = [PY, "-u", os.path.join(HERE, "train_p1.py")] + args + ["--seed", str(seed)]
        jobs.append((tag, cmd, log))

print(f"TOTAL JOBS {len(jobs)}", flush=True)
for tag, cmd, log in jobs:
    if os.path.isfile(log) and "features_window" in open(log, encoding="utf-8", errors="replace").read():
        print(f"[SKIP] {tag}", flush=True); continue
    print(f"[RUN ] {tag}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[DONE] {tag} exit={p.returncode} {time.time()-t0:.0f}s", flush=True)
    if p.returncode != 0:
        print(f"[WARN] see {log}", flush=True)
print("ALL DONE", flush=True)
