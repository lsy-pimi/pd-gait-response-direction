"""线性探针：直接用归一化关节窗口做服药/严重度的窗级分类。

如果线性模型在关节上就能达到高准确率，说明深度模型的 0.978 是信号本身强，
而非训练流程泄漏；如果线性模型只有 0.6 左右而深度模型 0.98，则需怀疑模型侧问题。
"""
import paths as _paths
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

BASE = str(_paths.DATA)


def run(cohort, fold_file, label_key, n_class):
    d = np.load(os.path.join(BASE, "processed", f"{cohort}.npz"))
    X = d["joints"].reshape(len(d["joints"]), -1)
    y = d[label_key]
    subj = d["subject"]
    folds = pickle.load(open(os.path.join(BASE, "folds", "UPDRS_Datasets", fold_file), "rb"))

    preds, gts = [], []
    for k, v in folds.items():
        tr = np.isin(subj, np.array(v["train"], dtype=str))
        te = np.isin(subj, np.array(v["eval"], dtype=str))
        if y[tr].min() < 0 or y[te].min() < 0:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000, C=0.1)
        clf.fit(sc.transform(X[tr]), y[tr])
        preds.append(clf.predict(sc.transform(X[te])))
        gts.append(y[te])
    y, p = np.concatenate(gts), np.concatenate(preds)
    print(f"{cohort} {label_key} 线性探针(窗级): n={len(y)} "
          f"Acc={accuracy_score(y,p):.3f} F1={f1_score(y,p,average='macro'):.3f} "
          f"Kappa={cohen_kappa_score(y,p):.3f}")


if __name__ == "__main__":
    run("BMCLab", "BMCLab_6fold_participants.pkl", "medication", 2)
    run("BMCLab", "BMCLab_6fold_participants.pkl", "severity", 3)
    run("PD-GaM", "PD-GaM_6fold_participants.pkl", "severity", 4)
