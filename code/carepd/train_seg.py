# -*- coding: utf-8 -*-
"""段级复现：整段输入 + ConvAutoEnc 分类器，对齐 GAITGen 的下游管线（17 关节版本）。

与窗级管线的唯一差别是训练/推理单位：这里一个 walk 一条序列、一个标签。
用于回答两个问题：
  1) 段级训练能否把 2 级（中等严重度）的 F1 从 0.375 抬起来；
  2) 在作者划分上能否接近 GAITGen 表 2 的 0.66。

用法：python train_seg.py --epochs 30 --seeds 0 1 2 3 4
输出：results/seg_convae.json / .log
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_p1 as T  # noqa: E402 仅复用 FOLD_DIR / RES_DIR
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score, confusion_matrix  # noqa: E402

SEG = os.path.join(T.PROC, "PD-GaM_seg.npz")
AUTH = os.path.join(T.FOLD_DIR, "PD-GaM_authors_fixed.pkl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ConvAE(nn.Module):
    """1D 卷积编码器 + 掩码均值池化 + 线性头。参数量约 0.3M，刻意小于窗级 Transformer。"""

    def __init__(self, cin=17 * 3, ncls=4, ch=(64, 128, 256, 256), ordinal=False):
        super().__init__()
        self.ordinal = ordinal
        layers, c0 = [], cin
        for c in ch:
            layers += [nn.Conv1d(c0, c, 5, stride=2, padding=2), nn.BatchNorm1d(c), nn.ReLU(inplace=True)]
            c0 = c
        self.enc = nn.Sequential(*layers)
        self.head = nn.Linear(c0, ncls - 1 if ordinal else ncls)

    def forward(self, x, mask=None):
        # x [B,T,17,3] -> [B,T,51] -> [B,51,T]
        if x.dim() == 4:
            x = x.reshape(x.size(0), x.size(1), -1)
        h = self.enc(x.transpose(1, 2))
        if mask is None:
            h = h.mean(-1)
        else:
            # 4 层 stride=2 → 总下采样 16 倍；按下采样后的时间点回取 mask
            idx = (torch.arange(h.size(-1), device=mask.device) * 16).clamp(max=mask.size(1) - 1)
            m = mask[:, idx].float()
            h = (h * m.unsqueeze(1)).sum(-1) / m.sum(-1, keepdim=True).clamp(min=1.0)
        z = self.head(h)
        if not self.ordinal:
            return z, torch.softmax(z, -1)
        p = torch.sigmoid(z)
        p = torch.cummin(p, dim=-1).values  # 强制 P(y>0) >= P(y>1) >= P(y>2)
        p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
        probs = torch.stack([1 - p0, (p0 - p1).clamp(min=0), (p1 - p2).clamp(min=0), p2], -1)
        return z, probs / probs.sum(-1, keepdim=True).clamp(min=1e-6)


def pad_crop(seq, L, rng=None, center=False):
    """变长 T×17×3 -> 固定 L，返回 (x, mask)。长随机/中心裁剪，短尾部填充。"""
    T_, J, C = seq.shape
    if T_ >= L:
        if center:
            st = (T_ - L) // 2
        else:
            st = rng.integers(0, T_ - L + 1)
        return seq[st:st + L], np.ones(L, np.float32)
    out = np.zeros((L, J, C), np.float32)
    out[:T_] = seq
    m = np.zeros(L, np.float32)
    m[:T_] = 1.0
    return out, m


def evaluate(model, joints, idx, sev, L, mu, sd, ncrop=1):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in idx:
            xs, ms = [], []
            for k in range(ncrop):
                if ncrop == 1:
                    s, m = pad_crop(joints[i], L, center=True)
                else:
                    T_ = len(joints[i])
                    if T_ >= L:
                        st = int(round((T_ - L) * k / max(1, ncrop - 1)))
                        s, m = joints[i][st:st + L], np.ones(L, np.float32)
                    else:
                        s, m = pad_crop(joints[i], L, center=True)
                xs.append((s - mu.reshape(17, 3)) / sd.reshape(17, 3))
                ms.append(m)
            x = torch.tensor(np.stack(xs), dtype=torch.float32, device=DEVICE)
            m = torch.tensor(np.stack(ms), dtype=torch.float32, device=DEVICE)
            _, pr = model(x, m)
            p = pr.mean(0)
            probs.append(p.cpu().numpy())
    probs = np.stack(probs)
    y = sev[idx]
    pred = probs.argmax(1)
    labels = list(range(int(y.max()) + 1))  # 目标域可能缺 3 级，只在实际出现的类上算 macro
    out = {"acc": float(accuracy_score(y, pred)),
           "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
           "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
           "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
           "per_class_f1": {int(k): float(v) for k, v in
                            zip(labels, f1_score(y, pred, average=None, labels=labels, zero_division=0))},
           "per_class_support": {int(k): int((y == k).sum()) for k in labels},
           "cm": confusion_matrix(y, pred, labels=labels).tolist()}
    keep = y <= 2
    out["f1_macro_0to2"] = float(f1_score(y[keep], pred[keep], average="macro", zero_division=0))
    return out, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--L", type=int, default=192)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--ordinal", action="store_true", help="累积 logits 的有序分类头")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    d = np.load(SEG, allow_pickle=True)
    joints = d["joints"]
    sev = d["severity"].astype(np.int64)
    subj = d["subject"]
    walk = d["walk"]
    import pickle
    split = pickle.load(open(AUTH, "rb"))[1]
    tr = np.where(np.isin(subj, np.array(split["train"], dtype=str)))[0]
    te = np.where(np.isin(subj, np.array(split["eval"], dtype=str)))[0]
    print(f"train {len(tr)} walks / test {len(te)} walks, L={args.L}")

    # 训练集全局统计量（只用训练受试者）
    stack = np.concatenate([joints[i] for i in tr], 0)
    mu = stack.reshape(-1, 17 * 3).mean(0).astype(np.float32)
    sd = (stack.reshape(-1, 17 * 3).std(0) + 1e-5).astype(np.float32)
    mu_t = np.tile(mu, args.L)   # 与 reshape(B, L*51) 的时间平铺顺序一致
    sd_t = np.tile(sd, args.L)

    cw = None
    if args.class_weight:
        cnt = np.bincount(sev[tr], minlength=4).astype(np.float32)
        cw = torch.tensor((cnt.sum() / (4 * np.maximum(cnt, 1))), dtype=torch.float32, device=DEVICE)

    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = ConvAE(ordinal=args.ordinal).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best = None
        for ep in range(args.epochs):
            model.train()
            order = rng.permutation(len(tr))
            tot = 0.0
            for b in range(0, len(order), args.bs):
                sel = tr[order[b:b + args.bs]]
                if len(sel) < 2:
                    continue
                xs, ms = zip(*[pad_crop(joints[i], args.L, rng) for i in sel])
                xb = np.stack(xs).reshape(len(sel), -1)
                x = torch.tensor((xb - mu_t) / sd_t, dtype=torch.float32, device=DEVICE).reshape(
                    len(sel), args.L, 17, 3)
                m = torch.tensor(np.stack(ms), dtype=torch.float32, device=DEVICE)
                y = torch.tensor(sev[sel], dtype=torch.long, device=DEVICE)
                z, _ = model(x, m)
                if args.ordinal:
                    tgt = torch.stack([(y > k).float() for k in range(3)], -1)
                    loss = F.binary_cross_entropy_with_logits(z, tgt)
                else:
                    loss = F.cross_entropy(z, y, weight=cw)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                tot += float(loss) * len(sel)
            if (ep + 1) % 10 == 0:
                print(f"  seed{seed} ep{ep+1}/{args.epochs} loss {tot/len(tr):.4f}", flush=True)
        m1, _ = evaluate(model, joints, te, sev, args.L, mu, sd, ncrop=1)
        m5, _ = evaluate(model, joints, te, sev, args.L, mu, sd, ncrop=5)
        runs.append({"seed": seed, "center": m1, "crop5": m5})
        print(f"  seed{seed} center: macroF1={m1['f1_macro']:.4f} c2={m1['per_class_f1'][2]:.3f} "
              f"c3={m1['per_class_f1'][3]:.3f} | crop5: macroF1={m5['f1_macro']:.4f}", flush=True)

    summ = {}
    for k in ("center", "crop5"):
        for met in ("acc", "f1_macro", "f1_weighted", "qwk", "f1_macro_0to2"):
            v = [r[k][met] for r in runs]
            summ[f"{k}_{met}"] = {"mean": float(np.mean(v)), "std": float(np.std(v)),
                                  "min": float(np.min(v)), "max": float(np.max(v))}
        summ[f"{k}_per_class"] = {c: {"mean": float(np.mean([r[k]["per_class_f1"][c] for r in runs])),
                                      "std": float(np.std([r[k]["per_class_f1"][c] for r in runs]))}
                                  for c in range(4)}
    print("\n===== 段级 ConvAutoEnc（作者划分）=====")
    for k in ("center", "crop5"):
        print(f"{k:7s} macroF1={summ[k+'_f1_macro']['mean']:.4f}±{summ[k+'_f1_macro']['std']:.4f} "
              f"weighted={summ[k+'_f1_weighted']['mean']:.4f} acc={summ[k+'_acc']['mean']:.4f} "
              f"QWK={summ[k+'_qwk']['mean']:.3f} "
              f"c2={summ[k+'_per_class'][2]['mean']:.3f} c3={summ[k+'_per_class'][3]['mean']:.3f} "
              f"0-2={summ[k+'_f1_macro_0to2']['mean']:.3f}")

    out = os.path.join(T.RES_DIR, f"seg_convae{args.tag}.json")
    json.dump({"runs": runs, "summary": summ, "epochs": args.epochs, "L": args.L,
               "class_weight": args.class_weight, "n_train": len(tr), "n_test": len(te)},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
