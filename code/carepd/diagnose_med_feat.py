"""诊断 med_feat 组合出现 Acc/F1/Kappa=1.000 的原因。

检查三件事：
1. 只用 15 维步态特征 + 简单分类器（LogReg / RF）做受试者级服药预测，
   看特征本身是否已经近乎完美可分离。
2. 每个受试者的服药标签是否高度单一（多数投票是否退化为常数预测）。
3. 训练/测试折之间是否存在受试者重叠或 walk id 重叠。
"""
import paths as _paths
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

DATA = str(_paths.DATA)
FOLD = os.path.join(DATA, "folds", "UPDRS_Datasets", "BMCLab_6fold_participants.pkl")
PROC = os.path.join(DATA, "processed", "BMCLab.npz")


def subject_vote(y, p, subj):
    ys, ps = [], []
    for s in np.unique(subj):
        idx = subj == s
        ys.append(int(np.bincount(y[idx].astype(int)).argmax()))
        ps.append(int(np.bincount(p[idx].astype(int)).argmax()))
    return np.array(ys), np.array(ps)


def main():
    d = np.load(PROC)
    feat, med, subj, walks = d["feat"], d["medication"], d["subject"], d["walk"]
    folds = pickle.load(open(FOLD, "rb"))

    print("=== 1. 每受试者服药标签分布（多数类占比） ===")
    for s in np.unique(subj):
        idx = subj == s
        c = np.bincount(med[idx].astype(int), minlength=2)
        print(f"  {s}: ON={c[0]:4d} OFF={c[1]:4d}  多数类占比={c.max()/c.sum():.3f}")

    print("\n=== 2. 折间重叠检查 ===")
    all_test = []
    for k, v in folds.items():
        tr, te = set(v["train"]), set(v["eval"])
        print(f"  fold {k}: train={len(tr)} eval={len(te)} overlap={tr & te}")
        all_test += list(te)
    print(f"  测试受试者出现次数唯一性: {len(set(all_test))}/{len(all_test)}")

    print("\n=== 3. 特征 + 简单分类器的受试者级服药预测 ===")
    for name, clf in [("LogReg", LogisticRegression(max_iter=2000)),
                      ("RF", RandomForestClassifier(n_estimators=200, random_state=0))]:
        ys_all, ps_all = [], []
        for k, v in folds.items():
            tr = np.isin(subj, np.array(v["train"], dtype=str))
            te = np.isin(subj, np.array(v["eval"], dtype=str))
            sc = StandardScaler().fit(feat[tr])
            Xtr, Xte = sc.transform(feat[tr]), sc.transform(feat[te])
            clf.fit(Xtr, med[tr])
            p = clf.predict(Xte)
            y, p = subject_vote(med[te], p, subj[te])
            ys_all.append(y); ps_all.append(p)
        y, p = np.concatenate(ys_all), np.concatenate(ps_all)
        print(f"  {name}: Acc={accuracy_score(y,p):.3f} F1={f1_score(y,p,pos_label=1):.3f} "
              f"Kappa={cohen_kappa_score(y,p):.3f}  pred={p.tolist()}")

    print("\n=== 4. 多数类基线 ===")
    preds = []
    for s in np.unique(subj):
        idx = subj == s
        preds.append(int(np.bincount(med[idx].astype(int)).argmax()))
    y = np.array([int(np.bincount(med[subj == s].astype(int)).argmax()) for s in np.unique(subj)])
    print(f"  Acc={accuracy_score(y, np.array(preds)):.3f} (按定义应为 1.000)")


if __name__ == "__main__":
    main()
