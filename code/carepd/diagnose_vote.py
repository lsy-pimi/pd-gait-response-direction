"""验证：受试者级多数投票是否把中等的窗级准确率放大成接近完美。

用简单分类器（LogReg）在特征上做服药预测，同时报窗级和受试者级指标。
"""
import paths as _paths
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

DATA = str(_paths.DATA)
FOLD = os.path.join(DATA, "folds", "UPDRS_Datasets", "BMCLab_6fold_participants.pkl")
PROC = os.path.join(DATA, "processed", "BMCLab.npz")


def main():
    d = np.load(PROC)
    feat, med, subj = d["feat"], d["medication"], d["subject"]
    folds = pickle.load(open(FOLD, "rb"))

    win_y, win_p, sub_y, sub_p = [], [], [], []
    for k, v in folds.items():
        tr = np.isin(subj, np.array(v["train"], dtype=str))
        te = np.isin(subj, np.array(v["eval"], dtype=str))
        sc = StandardScaler().fit(feat[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(feat[tr]), med[tr])
        p = clf.predict(sc.transform(feat[te]))
        win_y.append(med[te]); win_p.append(p)
        for s in np.unique(subj[te]):
            idx = subj[te] == s
            sub_y.append(int(np.bincount(med[te][idx].astype(int)).argmax()))
            sub_p.append(int(np.bincount(p[idx].astype(int)).argmax()))
    wy, wp = np.concatenate(win_y), np.concatenate(win_p)
    sy, sp = np.array(sub_y), np.array(sub_p)
    print("窗级:    ", f"Acc={accuracy_score(wy,wp):.3f} F1={f1_score(wy,wp,pos_label=1):.3f} Kappa={cohen_kappa_score(wy,wp):.3f}")
    print("受试者级:", f"Acc={accuracy_score(sy,sp):.3f} F1={f1_score(sp,sy,pos_label=1):.3f} Kappa={cohen_kappa_score(sy,sp):.3f}")
    print("受试者级 ground truth = 每个受试者的多数类；预测 = 每窗预测的多数类")
    print("若窗级有 0.6~0.7 准确率，多数投票很容易把受试者级推到接近 1.0")


if __name__ == "__main__":
    main()
