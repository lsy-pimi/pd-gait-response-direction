# -*- coding: utf-8 -*-
"""诊断三类特征在同一探针下的可分性：官方编码器 / 原始关节 / 手工特征。"""
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from train_p1 import PROC, fold_file

cohort = "BMCLab"
d = np.load(os.path.join(PROC, f"{cohort}_win90.npz"))
sev, subj, feat15 = d["severity"], d["subject"], d["feat"]
j = d["joints"].astype(np.float32)
print("ncls", int(sev.max()) + 1, "windows", len(sev), "feat15", feat15.shape)

enc = {}
for view in ("backright", "side_right"):
    enc[view] = np.load(os.path.join(os.path.dirname(__file__), "features",
                                     f"{cohort}_motionbert_{view}.npy"))
sets = {"enc_backright": enc["backright"], "enc_side_right": enc["side_right"],
        "raw_joints": j.reshape(len(j), -1), "handcrafted15": feat15}

with open(fold_file(cohort, "6fold"), "rb") as f:
    folds = pickle.load(f)

for name, X in sets.items():
    for C in (1e-3, 1e-2, 1e-1):
        f1s = []
        for k in (1, 2, 3, 4, 5, 6):
            tr = np.isin(subj, np.array(folds[k]["train"], dtype=str))
            te = np.isin(subj, np.array(folds[k]["eval"], dtype=str))
            if tr.sum() < 10 or te.sum() < 1:
                continue
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(C=C, max_iter=2000, multi_class="multinomial"))
            clf.fit(X[tr], sev[tr])
            f1s.append(f1_score(sev[te], clf.predict(X[te]), average="macro", zero_division=0))
        print(f"{name:16s} C={C:<6g} macroF1={np.mean(f1s):.3f}  folds={['%.3f' % v for v in f1s]}",
              flush=True)
