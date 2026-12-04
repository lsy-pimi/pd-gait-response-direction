# -*- coding: utf-8 -*-
"""跨队列适配的廉价基线：no-adapt / AdaBN / 目标域伪标签自训练。

目的：在证明"生成增广有用"之前，先量出不用生成能做到多少。
若 AdaBN 或自训练就能追平，生成增广的独立贡献不成立。

用法：python adapt_baselines.py --seeds 0 1 2 3 4 --targets T-SDU-PD BMCLab
输出：results/adapt_baselines.json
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

DEVICE = S.DEVICE
SUFFIX = "_canonseg"


def load_seg(cohort):
    d = np.load(os.path.join(T.PROC, f"{cohort}{SUFFIX}.npz"), allow_pickle=True)
    return d["joints"], d["severity"].astype(np.int64), d["subject"]


def all_batches(joints, idx, L, mu_t, sd_t, bs=64, shuffle=None):
    for b in range(0, len(idx), bs):
        sel = idx[b:b + bs]
        if len(sel) < 2:
            continue
        xs, ms = zip(*[S.pad_crop(joints[i], L, center=True) for i in sel])
        xb = np.stack(xs).reshape(len(sel), -1)
        x = torch.tensor((xb - mu_t) / sd_t, dtype=torch.float32, device=DEVICE).reshape(
            len(sel), L, 17, 3)
        m = torch.tensor(np.stack(ms), dtype=torch.float32, device=DEVICE)
        yield x, m


def adabn(model, joints, idx, L, mu_t, sd_t, passes=3):
    """用目标域无标签数据重估 BN 统计量（AdaBN）。只动 running stats，不改权重。"""
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        for _ in range(passes):
            for x, m in all_batches(joints, idx, L, mu_t, sd_t):
                model(x, m)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def self_train(model, joints, idx, L, mu_t, sd_t, rounds=2, thresh=0.9, lr=2e-4):
    """目标域伪标签自训练：只保留高置信样本，低学习率微调。"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(rounds):
        model.eval()
        xs, ms, ys = [], [], []
        with torch.no_grad():
            for x, m in all_batches(joints, idx, L, mu_t, sd_t):
                _, pr = model(x, m)
                conf, lab = pr.max(-1)
                keep = conf >= thresh
                if keep.any():
                    xs.append(x[keep]); ms.append(m[keep]); ys.append(lab[keep])
        if not xs:
            break
        X, M, Y = torch.cat(xs), torch.cat(ms), torch.cat(ys)
        model.train()
        for b in range(0, len(X), 32):
            z, _ = model(X[b:b + 32], M[b:b + 32])
            loss = F.cross_entropy(z, Y[b:b + 32])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--L", type=int, default=192)
    ap.add_argument("--targets", nargs="+", default=["T-SDU-PD", "BMCLab"])
    args = ap.parse_args()

    j_src, s_src, subj_src = load_seg("PD-GaM")
    split = pickle.load(open(S.AUTH, "rb"))[1]
    tr = np.where(np.isin(subj_src, np.array(split["train"], dtype=str)))[0]
    te = np.where(np.isin(subj_src, np.array(split["eval"], dtype=str)))[0]

    stack = np.concatenate([j_src[i] for i in tr], 0)
    mu = stack.reshape(-1, 51).mean(0).astype(np.float32)
    sd = (stack.reshape(-1, 51).std(0) + 1e-5).astype(np.float32)
    mu_t, sd_t = np.tile(mu, args.L), np.tile(sd, args.L)
    cnt = np.bincount(s_src[tr], minlength=4).astype(np.float32)
    cw = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)

    tgt = {c: load_seg(c) for c in args.targets}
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

        import copy as _copy
        base = _copy.deepcopy(model.state_dict())
        run = {"seed": seed, "source": S.evaluate(model, j_src, te, s_src, args.L, mu, sd)[0]}
        for c in args.targets:
            jt, st, _ = tgt[c]
            idx = np.arange(len(st))
            m0 = S.evaluate(model, jt, idx, st, args.L, mu, sd)[0]
            # AdaBN
            model.load_state_dict(base)
            model = adabn(model, jt, idx, args.L, mu_t, sd_t)
            m1 = S.evaluate(model, jt, idx, st, args.L, mu, sd)[0]
            # AdaBN + 自训练
            model.load_state_dict(base)
            model = adabn(model, jt, idx, args.L, mu_t, sd_t)
            model = self_train(model, jt, idx, args.L, mu_t, sd_t)
            m2 = S.evaluate(model, jt, idx, st, args.L, mu, sd)[0]
            run[c] = {"no_adapt": m0, "adabn": m1, "adabn_selftrain": m2}
        model.load_state_dict(base)
        runs.append(run)
        print(f"\nseed {seed}: src={run['source']['f1_macro']:.3f}", flush=True)
        for c in args.targets:
            r = run[c]
            print(f"  {c:10s} no-adapt={r['no_adapt']['f1_macro']:.4f} "
                  f"AdaBN={r['adabn']['f1_macro']:.4f} (+{r['adabn']['f1_macro']-r['no_adapt']['f1_macro']:+.4f}) "
                  f"AdaBN+ST={r['adabn_selftrain']['f1_macro']:.4f} "
                  f"(+{r['adabn_selftrain']['f1_macro']-r['no_adapt']['f1_macro']:+.4f})", flush=True)

    print("\n===== 汇总（均值 ± SD）=====")
    summ = {}
    for c in args.targets:
        for k in ("no_adapt", "adabn", "adabn_selftrain"):
            v = [r[c][k]["f1_macro"] for r in runs]
            summ[f"{c}|{k}"] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
            print(f"  {c:10s} {k:16s} {np.mean(v):.4f}±{np.std(v):.4f}")

    out = os.path.join(T.RES_DIR, "adapt_baselines.json")
    json.dump({"runs": runs, "summary": summ}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
