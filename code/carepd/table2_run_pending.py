# -*- coding: utf-8 -*-
"""表 II 补跑（排除 DiffuseGaitNet [17]）：把 T20 中所有 '—' 单元格补齐为 3 种子均值±标准差。

复用已有结果，仅跑缺口：
  - 外部基线 + enc：mixste / gaitformer / enc × PD-GaM / 3DGait × (6fold, loso) × seed0/1/2
    （rf 三队列全部 3 种子已齐全；mixste PD-GaM 6fold 缺 seed2）
  - Ours PD-GaM / 3DGait LOSO 缺 seed1/2（seed0 已有 p11）

断点续跑：每个 job 完成判据是对应 npz 存在（外部基线）或日志含 features_window（Ours）；
已完成的自动跳过。顺序执行，避免抢单卡。逐 job 记录耗时到 orchestrator 日志。

用法： python -u table2_run_pending.py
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
ORCH = os.path.join(LOGDIR, "_orchestrator_pending.log")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ORCH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


jobs = []

# ---- 外部基线 + enc：PD-GaM / 3DGait，6fold + loso，seed0/1/2 ----
# 按 (队列, 协议) 分块，块内方法顺序 enc(最快) -> mixste -> gaitformer(最慢)，便于先出结果
for cohort in ("PD-GaM", "3DGait"):
    for proto in ("6fold", "loso"):
        for method in ("enc", "mixste", "gaitformer"):
            for seed in (0, 1, 2):
                tag = f"{method}_{cohort}_{proto}_seed{seed}"
                out = os.path.join(OUT, f"{method}_{cohort}_{proto}_seed{seed}.npz")
                cmd = [PY, "-u", os.path.join(HERE, "table2_baselines_3seed.py"),
                       "--method", method, "--cohort", cohort,
                       "--protocol", proto, "--seed", str(seed)]
                jobs.append((tag, cmd, lambda p=out: os.path.isfile(p)))

# ---- Ours PD-GaM / 3DGait LOSO seed1/2（seed0 已有 p11）----
for cohort in ("PD-GaM", "3DGait"):
    for seed in (1, 2):
        tag = f"ours_{cohort}_loso_seed{seed}"
        logp = os.path.join(LOGDIR, tag + ".log")
        cmd = [PY, "-u", os.path.join(HERE, "train_p1.py"),
               "--cohorts", cohort, "--folds", "loso", "--epochs", "50", "--seed", str(seed)]
        jobs.append((tag, cmd, lambda p=logp: os.path.isfile(p) and
                     "features_window" in open(p, encoding="utf-8", errors="replace").read()))

total = len(jobs)
pending = [j for j in jobs if not j[2]()]
log(f"=== TABLE2 PENDING START | total={total} pending={len(pending)} ===")

t_all = time.time()
for i, (tag, cmd, done) in enumerate(jobs, 1):
    if done():
        log(f"[{i}/{total}] [SKIP] {tag}")
        continue
    lp = os.path.join(LOGDIR, tag + ".log")
    log(f"[{i}/{total}] [RUN ] {tag}")
    t0 = time.time()
    with open(lp, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    ok = done()
    log(f"[{i}/{total}] [{'OK  ' if ok and p.returncode == 0 else 'FAIL'}] "
        f"{tag} exit={p.returncode} {dt:.0f}s ({dt/60:.1f}min)")
    if not (ok and p.returncode == 0):
        log(f"        see {lp}")

log(f"=== TABLE2 PENDING DONE | elapsed {(time.time()-t_all)/3600:.2f} h ===")
