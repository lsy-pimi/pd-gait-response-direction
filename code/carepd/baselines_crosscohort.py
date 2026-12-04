# -*- coding: utf-8 -*-
"""跨队列协议（P2 fixed split）下的传统基线：15 维特征 + RF/HistGB。
与 train_p2.py 完全一致：留出队列全部不参与训练，其余三队列 train 受试者并集训练。
按队列各自统计量归一化（无标签信息），窗级指标。"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_p2 import load_pool, COHORTS, FIXED
from train_p1 import PROC, FOLD_DIR, metrics_sev
import pickle


def run(model_name):
    joints, sev, med, feat, subj, coh = load_pool()
    for holdout in COHORTS:
        src = [c for c in COHORTS if c != holdout]
        ftrs, strs = [], []
        for c in src:
            idx = coh == c
            fm = feat[idx].mean(0); fs = feat[idx].std(0) + 1e-5
            ftrs.append((feat[idx] - fm) / fs)
            strs.append(sev[idx])
        hi = coh == holdout
        fm = feat[hi].mean(0); fs = feat[hi].std(0) + 1e-5
        Fn = (feat[hi] - fm) / fs
        split = pickle.load(open(os.path.join(FOLD_DIR, FIXED[holdout]), "rb"))[1]
        eval_ids = set(f"{holdout}:{s}" for s in split["eval"])
        te = np.array([s in eval_ids for s in subj[hi]])
        m = (RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)
             if model_name == "rf" else HistGradientBoostingClassifier(max_iter=300, random_state=0))
        Xs = np.concatenate(ftrs); Ys = np.concatenate(strs)
        k = Ys >= 0
        m.fit(Xs[k], Ys[k])
        res = metrics_sev(sev[hi][te], m.predict(Fn[te]))
        print(f"holdout={holdout:9s} {model_name:6s} sev win F1 {res['f1']:.3f} "
              f"acc {res['acc']:.3f} κ {res['kappa']:.3f}", flush=True)


if __name__ == "__main__":
    run("rf")
    run("histgb")
