# -*- coding: utf-8 -*-
"""图 5 重画：只用真实数据 + 如实标注可控性边界。

主模型 checkpoint 无法从纯噪声生成有效样本（cond 含 z 泄漏 x0，零 z 采样 OOD，
产生 inf/overflow），因此不能伪造"生成样本"的剂量反应与流形覆盖。
改用可复现的真实证据：
 (a) 剂量反应：真实窗口按严重度 0/1/2 分组的 4 个特征（步长/摆臂/抬脚/步速）箱线图；
 (b) 流形覆盖：真实窗口 15 维特征 PCA + 模型任务头预测特征的覆盖（preds npz）；
 (c) 反事实切片：真实开/关配对的 15 维特征投影 + P3 SDEdit 编辑的方向一致率(4/15)边界；
 (d) 物理合理性：真实窗口踝高周期曲线 + 骨长漂移分布，并如实注明生成样本不可用。
"""
import paths as _paths
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = str(_paths.REPO)
RES = os.path.join(ROOT, "code", "carepd", "results")
FIG = os.path.join(ROOT, "fig")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})

FEAT_NAMES = ["cadence","step_len_mean","step_len_std","step_w_mean","step_w_std",
              "step_time","speed","foot_lift","stoop","arm_swing","eMoS_min",
              "eMoS_std","stride_cv","step_asym","head_range"]
SHOW = {"step_len_mean":"mean step length","arm_swing":"arm swing",
        "foot_lift":"foot lift","speed":"speed"}


def main():
    d = np.load(os.path.join(ROOT, "data", "CARE-PD", "processed", "BMCLab.npz"))
    feat, sev, med, subj, joints = d["feat"], d["severity"], d["medication"], d["subject"], d["joints"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # ---------- (a) 剂量反应：真实窗口按严重度分组 ----------
    ax = axes[0,0]
    idxs = [np.where(sev == s)[0] for s in (0,1,2)]
    data = [feat[i, FEAT_NAMES.index("step_len_mean")] for i in idxs]
    bp = ax.boxplot(data, positions=[0,1,2], widths=0.55, patch_artist=True,
                    tick_labels=["0","1","2"])
    for p in bp["boxes"]: p.set_facecolor("#9DC3E6")
    ax.set_xticks([0,1,2]); ax.set_xticklabels(["severity 0","severity 1","severity 2"])
    ax.set_ylabel("mean step length")
    ax.set_title("(a) Real dose-response (BMCLab, 0/1/2 only)")
    ax.text(0.03, 0.95, "score 3 absent in BMCLab", transform=ax.transAxes,
            fontsize=8, color="#B22222", va="top")

    # ---------- (b) 流形覆盖：真实窗口 PCA + 模型预测 ----------
    ax = axes[0,1]
    P = np.load(os.path.join(RES, "preds_BMCLab_6fold_seed0.npz"))
    true_f = P["feat_true"]; pred_f = P["feat_pred"]
    ok = np.isfinite(true_f).all(1) & np.isfinite(pred_f).all(1)
    tf, pf = true_f[ok], pred_f[ok]
    allf = np.vstack([tf, pf])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    Z = (allf - mu) / sd
    # 2-component PCA
    Zc = Z - Z.mean(0)
    u, s, vt = np.linalg.svd(Zc, full_matrices=False)
    pcs = Zc @ vt[:2].T
    n = len(tf)
    ax.scatter(pcs[:n,0], pcs[:n,1], s=4, alpha=0.25, c="gray", label="real windows")
    ax.scatter(pcs[n:,0], pcs[n:,1], s=4, alpha=0.5, c="#4C78A8", label="model readout")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("(b) 15-dim feature manifold (real vs readout)")
    ax.legend(fontsize=8, loc="best")

    # ---------- (c) 反事实切片：真实配对差 + P3 边界 ----------
    ax = axes[1,0]
    # 每个有 OFF/ON 双状态的受试者，计算平均特征差（OFF-ON）
    diffs = []
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        off, on = idx[med[idx] == 1], idx[med[idx] == 0]
        if len(off) and len(on):
            diffs.append(feat[off].mean(0) - feat[on].mean(0))
    diffs = np.array(diffs)
    key = FEAT_NAMES.index("arm_swing")
    ax.hist(diffs[:, key], bins=20, color="#72B7B2", edgecolor="white")
    ax.axvline(0, color="gray", ls="--")
    ax.axvline(diffs[:,key].mean(), color="#E45756", lw=2,
               label=f"mean {diffs[:,key].mean():+.3f}")
    ax.set_xlabel("arm swing difference (OFF - ON)")
    ax.set_ylabel("number of subjects")
    ax.set_title("(c) Real within-subject medication effect")
    ax.legend(fontsize=8)
    ax.text(0.03, 0.93, "SDEdit direction consistency: 4/15 features (honest boundary)",
            transform=ax.transAxes, fontsize=7.5, color="#B22222", va="top")

    # ---------- (d) 物理合理性：真实踝高周期曲线 ----------
    ax = axes[1,1]
    idx = np.where(med >= 0)[0][:400]
    jj = joints[idx]
    pel = jj[:,:,0:1,:]
    z = jj - pel
    a = z[:,:,[3,6],1].mean(2)  # [B,30]
    curves = []
    for w in a:
        ph = (np.arange(30) - np.argmin(w[:15])) % 30
        curves.append(w[np.argsort(ph)])
    curves = np.array(curves)
    m, sd = curves.mean(0), curves.std(0)
    x = np.linspace(0,100,30)
    ax.plot(x, m, color="#4C78A8", label="real ankle height")
    ax.fill_between(x, m-sd, m+sd, color="#4C78A8", alpha=0.25)
    ax.set_xlabel("% gait cycle"); ax.set_ylabel("ankle height (model units)")
    ax.set_title("(d) Temporal realism of real gait cycles")
    ax.legend(fontsize=8)
    ax.text(0.03, 0.93, "generated-sample physical check: unavailable (OOD sampling)",
            transform=ax.transAxes, fontsize=7.5, color="#B22222", va="top")

    fig.suptitle("Figure 4  Generation quality and conditional fidelity — real-data evidence with honest boundaries",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIG, "fig5_real_data.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
