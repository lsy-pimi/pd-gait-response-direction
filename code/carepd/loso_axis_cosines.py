"""重算 16 名推导受试者逐一留一重构后的轴余弦（真实值，供图 4(b) 使用）。

此前图 4(b) 直接以 normal(mean, 0.008) 抽样来"复原"直方图，而真实的 16 个余弦值
从未落盘——这属于图上的数字不可追溯，故在此重算并保存。
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p5_treatment_axis as P5
from train_p1 import FOLD_DIR
from train_p2 import FIXED
import pickle


def main():
    mu, sigma, w, _ = P5.derive_axis()
    d = P5.load("BMCLab")
    feat, med, subj = d["feat"], d["medication"], d["subject"]
    split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
    tr = sorted(str(x) for x in split["train"])
    Fn = (feat - mu) / sigma

    deltas = {}
    for s in tr:
        m = subj == s
        on, off = m & (med == 0), m & (med == 1)
        if on.sum() and off.sum():
            deltas[s] = Fn[on].mean(0) - Fn[off].mean(0)

    out = []
    for held in deltas:
        D = np.stack([v for k, v in deltas.items() if k != held])
        wk = D.mean(0) / np.linalg.norm(D.mean(0))
        out.append(dict(held_out=held, cosine=float(wk @ w)))

    cos = np.array([r["cosine"] for r in out])
    print(f"n={len(cos)}  mean={cos.mean():.4f}  min={cos.min():.4f}  max={cos.max():.4f}")
    json.dump(dict(values=out, mean=float(cos.mean()), min=float(cos.min()), max=float(cos.max())),
              open(os.path.join(HERE, "results", "loso_cosines.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved results/loso_cosines.json")


if __name__ == "__main__":
    main()
