# -*- coding: utf-8 -*-
"""跨队列诊断：判断"跨队列增广"是否有着力点。

三件事：
  1) 类分布对比（源 PD-GaM vs 目标 T-SDU-PD / BMCLab）
  2) 15 维步态特征的域偏移量化（标准化均值差 SMD + 预测分布偏移）
  3) 跨队列基线：PD-GaM 训练 → 目标域直接测试，看掉多少、塌到哪一类

不做任何增广。若这一步目标域已经塌成单一类，增广无空间。

用法：python xq_diagnose.py [--seeds 0 1 2]
输出：results/xq_diagnose.json
"""
import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_p1 as T  # noqa: E402
import train_seg as S  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix  # noqa: E402

DEVICE = S.DEVICE
TARGETS = ["T-SDU-PD", "BMCLab"]
SUFFIX = "_canonseg"  # 必须用规范化坐标，否则三队列原点/朝向不同（见 §诊断）


def load_seg(cohort):
    d = np.load(os.path.join(T.PROC, f"{cohort}{SUFFIX}.npz"), allow_pickle=True)
    return d["joints"], d["severity"].astype(np.int64), d["subject"], d["walk"]


def feat_stats(cohort):
    """窗级 15 维特征（与段级同源，仅用于域偏移量化，不进模型）。优先 {c}.npz，退化到 {c}_win90.npz。"""
    for name in (f"{cohort}.npz", f"{cohort}_win90.npz"):
        p = os.path.join(T.PROC, name)
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            f = d["feat"].astype(np.float64)
            return f.mean(0), f.std(0) + 1e-8
    raise FileNotFoundError(f"{cohort}: neither .npz nor _win90.npz found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--L", type=int, default=192)
    args = ap.parse_args()

    # ---------- 1. 类分布 ----------
    print("=" * 60)
    print("类分布（段级）")
    dist = {}
    data = {}
    for c in ["PD-GaM"] + TARGETS:
        j, s, subj, walk = load_seg(c)
        data[c] = (j, s, subj, walk)
        cnt = np.bincount(s, minlength=4)
        dist[c] = {"n": int(len(s)), "counts": cnt.tolist(),
                   "ratio": (cnt / max(len(s), 1)).round(3).tolist(),
                   "subjects": int(len(np.unique(subj)))}
        print(f"  {c:10s} n={len(s):5d}  subjects={len(np.unique(subj)):3d}  "
              f"counts={cnt.tolist()}  ratio={dist[c]['ratio']}")

    # ---------- 2. 域偏移（15 维特征标准化均值差） ----------
    print("\n" + "=" * 60)
    print("15 维步态特征的域偏移（相对 PD-GaM，单位：源域 SD）")
    mu0, sd0 = feat_stats("PD-GaM")
    shift = {}
    for c in TARGETS:
        mu1, sd1 = feat_stats(c)
        smd = np.abs(mu1 - mu0) / sd0
        shift[c] = {"mean_abs_smd": float(smd.mean()), "max_smd": float(smd.max()),
                    "per_dim_smd": smd.round(3).tolist()}
        print(f"  {c:10s} |SMD| 均值={smd.mean():.2f}  最大={smd.max():.2f} （维度 {int(smd.argmax())}）")
        print(f"             逐维: {np.round(smd,1).tolist()}")

    # ---------- 3. 跨队列基线 ----------
    print("\n" + "=" * 60)
    print("跨队列基线：PD-GaM 训练 → 目标域直接测试")
    j_src, s_src, subj_src, _ = data["PD-GaM"]
    split = pickle.load(open(S.AUTH, "rb"))[1]
    tr = np.where(np.isin(subj_src, np.array(split["train"], dtype=str)))[0]
    te = np.where(np.isin(subj_src, np.array(split["eval"], dtype=str)))[0]

    stack = np.concatenate([j_src[i] for i in tr], 0)
    mu = stack.reshape(-1, 51).mean(0).astype(np.float32)
    sd = (stack.reshape(-1, 51).std(0) + 1e-5).astype(np.float32)
    mu_t, sd_t = np.tile(mu, args.L), np.tile(sd, args.L)
    cnt = np.bincount(s_src[tr], minlength=4).astype(np.float32)
    cw = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)

    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = S.ConvAE().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            model.train()
            order = rng.permutation(len(tr))
            for b in range(0, len(order), 32):
                sel = tr[order[b:b + 32]]
                if len(sel) < 2:
                    continue
                xs, ms = zip(*[S.pad_crop(j_src[i], args.L, rng) for i in sel])
                xb = np.stack(xs).reshape(len(sel), -1)
                x = torch.tensor((xb - mu_t) / sd_t, dtype=torch.float32, device=DEVICE).reshape(
                    len(sel), args.L, 17, 3)
                m = torch.tensor(np.stack(ms), dtype=torch.float32, device=DEVICE)
                y = torch.tensor(s_src[sel], dtype=torch.long, device=DEVICE)
                z, _ = model(x, m)
                loss = F.cross_entropy(z, y, weight=cw)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        run = {"seed": seed}
        # 源域测试
        m1, p1 = S.evaluate(model, j_src, te, s_src, args.L, mu, sd, ncrop=1)
        run["source_PD-GaM"] = m1
        # 目标域
        for c in TARGETS:
            jt, st, _, _ = data[c]
            mt, pt = S.evaluate(model, jt, np.arange(len(st)), st, args.L, mu, sd, ncrop=1)
            pred_ratio = np.bincount(pt.argmax(1), minlength=4) / len(pt)
            mt["pred_ratio"] = pred_ratio.round(3).tolist()
            mt["true_ratio"] = (np.bincount(st, minlength=4) / len(st)).round(3).tolist()
            run[c] = mt
        runs.append(run)

        print(f"\n  --- seed {seed} ---")
        print(f"  PD-GaM(测试) macroF1={m1['f1_macro']:.4f} acc={m1['acc']:.4f} "
              f"c2={m1['per_class_f1'][2]:.3f} c3={m1['per_class_f1'][3]:.3f}")
        for c in TARGETS:
            m2 = run[c]
            print(f"  {c:10s} macroF1={m2['f1_macro']:.4f} acc={m2['acc']:.4f} "
                  f"QWK={m2['qwk']:.3f}")
            print(f"             真实分布={m2['true_ratio']}  预测分布={m2['pred_ratio']}")
            pc = m2["per_class_f1"]
            print(f"             逐类F1=" + " ".join(f"{k}:{pc.get(k, float('nan')):.3f}" for k in range(4)))

    copy = {k: {"mean": float(np.mean([r[k]["f1_macro"] for r in runs])),
                "std": float(np.std([r[k]["f1_macro"] for r in runs])),
                "c2": float(np.mean([r[k]["per_class_f1"].get(2, float("nan")) for r in runs])),
                "pred_ratio": np.mean([r[k].get("pred_ratio", [0, 0, 0, 0]) for r in runs], 0).round(3).tolist()}
            for k in ["source_PD-GaM"] + TARGETS}
    print("\n" + "=" * 60)
    print("汇总（均值 ± SD）")
    for k, v in copy.items():
        print(f"  {k:14s} macroF1={v['mean']:.4f}±{v['std']:.4f}  c2={v['c2']:.3f}  预测分布={v['pred_ratio']}")

    out = os.path.join(T.RES_DIR, "xq_diagnose.json")
    json.dump({"dist": dist, "shift": shift, "runs": runs, "summary": copy},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
