# -*- coding: utf-8 -*-
"""精简版 CUDA 重跑：仅补全表 I 所需的 3 种子（6fold）与 1 种子（LOSO）。
顺序执行避免 GPU 争用。已在 cuda_rerun/ 完成的种子自动跳过。
"""
import paths as _paths
import os, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
OUT = os.path.join(HERE, "results", "cuda_rerun")

# (脚本, 参数, 结果文件标记, 完成判断关键字)
JOBS = []
for s in (1, 2):  # seed0 已完成
    JOBS.append(("baseline_enc_only_3task.py",
                 ["--epochs","50","--seed",str(s),"--jobs","BMCLab|6fold"],
                 f"enc_bm_6fold_s{s}.log", "enc-only(no-diff)"))
for s in (1, 2):  # seed0 已完成
    JOBS.append(("train_p1.py",
                 ["--cohorts","BMCLab","--folds","6fold","--epochs","50","--seed",str(s)],
                 f"ours_bm_6fold_s{s}.log", "severity_window"))
JOBS.append(("baseline_enc_only_3task.py",
             ["--epochs","50","--seed","0","--jobs","BMCLab|loso"],
             "enc_bm_loso_s0.log", "enc-only(no-diff)"))
JOBS.append(("train_p1.py",
             ["--cohorts","BMCLab","--folds","loso","--epochs","50","--seed","0"],
             "ours_bm_loso_s0.log", "severity_window"))
JOBS.append(("baseline_mixste.py", [], "base_mixste_all.log", "MixSTE"))
JOBS.append(("baseline_gaitformer.py", ["--jobs","BMCLab|6fold","PD-GaM|6fold","3DGait|6fold","BMCLab|loso"],
             "base_gaitformer_all.log", "RESULT"))

for script, args, tag, done_key in JOBS:
    log = os.path.join(OUT, tag)
    if os.path.exists(log) and done_key in open(log, encoding="utf-8", errors="replace").read():
        print("[SKIP]", tag, flush=True); continue
    cmd = [PY, "-u", os.path.join(HERE, script)] + args
    print("[RUN]", tag, flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[DONE] {tag} exit={p.returncode} {time.time()-t0:.0f}s", flush=True)
print("ESSENTIAL DONE", flush=True)
