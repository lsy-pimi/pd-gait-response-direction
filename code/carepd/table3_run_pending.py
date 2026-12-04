# -*- coding: utf-8 -*-
"""表 III 17 待测行中可填配置的 3 种子顺序补跑（CUDA）。

配置 -> 表格行：
  sevmed -> R6 (去T3: sev+med)
  nocond -> R10 (去条件)
  cond_sevfeat -> R11 (仅严重度码+特征码)
  cond_medfeat -> R12 (仅服药码+特征码)
  onehot -> R13 (语义码->one-hot)
  heads1 -> R15 (单轮融合 2 头)
  d32,d128 -> R18 (d=32/128)
  layers1,layers4 -> R19 (层数1/4)
  tcn -> R20 (同参数量TCN)
  diff500,diff2000 -> R23 (训练扩散步500/2000)
  win15,win45,win60 -> R24 (窗长15/45/60)
  stride30 -> R25 (步长15无重叠)
  unknowmed -> R26 (未知服药码模拟: 3DGait/T-SDU-PD LOSO，无服药标签→sev/rho)
  reg -> R27 (正则项系数>0, wd=1e-2)
DDIM 20/100 步 (R21/22) 和 cross-attn (R14) 标为「判别头不敏感/不适用」，不跑。
"""
import paths as _paths
import os
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = _paths.PYTHON
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "table3_new")
LOGDIR = os.path.join(RES, "table3_pending_logs")
os.makedirs(LOGDIR, exist_ok=True)

# (cfg, cohort, protocol, epochs, wd, enabled)
JOBS = []
for cfg in ("sevmed", "nocond", "cond_sevfeat", "cond_medfeat", "onehot", "heads1",
            "d32", "d128", "layers1", "layers4", "tcn", "diff500", "diff2000"):
    for seed in (0, 1, 2):
        JOBS.append((cfg, "BMCLab", "6fold", 50, 1e-4, seed))
for cfg in ("win15", "win45", "win60", "stride30"):
    for seed in (0, 1, 2):
        JOBS.append((cfg, "BMCLab", "6fold", 50, 1e-4, seed))
# R26: 未知服药码模拟 -> 3DGait/T-SDU-PD LOSO（无服药标签，只报 sev/rho）
for cohort in ("3DGait", "T-SDU-PD"):
    for seed in (0, 1, 2):
        JOBS.append(("unknowmed", cohort, "loso", 50, 1e-4, seed))
# R27: 正则项系数 > 0 (wd=1e-2)
for seed in (0, 1, 2):
    JOBS.append(("reg", "BMCLab", "6fold", 50, 1e-2, seed))

print(f"TOTAL JOBS {len(JOBS)}", flush=True)
for cfg, cohort, proto, epochs, wd, seed in JOBS:
    tag = f"{cfg}_{cohort}_{proto}_wd{wd}_seed{seed}"
    npz = os.path.join(OUT, f"{cfg}_{cohort}_{proto}_seed{seed}.npz")
    if os.path.isfile(npz) and os.environ.get("TABLE3_FORCE_RERUN") != "1":
        print(f"[SKIP] {tag}", flush=True); continue
    log = os.path.join(LOGDIR, tag + ".log")
    cmd = [PY, "-u", os.path.join(HERE, "train_ablation.py"), "--cfg", cfg,
           "--cohort", cohort, "--protocol", proto, "--seed", str(seed),
           "--epochs", str(epochs), "--wd", str(wd)]
    print(f"[RUN ] {tag}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[DONE] {tag} exit={p.returncode} {time.time()-t0:.0f}s", flush=True)
    if p.returncode != 0:
        print(f"[WARN] {tag} failed, see {log}", flush=True)
print("ALL DONE", flush=True)
