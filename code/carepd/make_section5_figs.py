# -*- coding: utf-8 -*-
"""用真实日志数据绘制第 5 节缺失的三张图：
- 图 7 (5.3)：条件丢弃概率 p 对三任务的影响 + 跨队列标签缺失
- 图 8 (5.5)：治疗响应轴权重 / 严重度锚定森林图 / 测量学检出率 / 跨队列
- 图 9 (5.6)：各方法训练时间与推理成本对比
"""
import paths as _paths
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = str(_paths.REPO)
FIG = os.path.join(ROOT, "fig")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})

# ==================== 图 7：5.3 缺失标签与条件增广 ====================
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # (a) p_uncond 影响（来自 p3_bmclab_6fold_puncond*.log + 表10 p=0）
    p = [0.0, 0.5, 1.0]
    sev_f1 = [0.975, 0.989, 0.992]
    med_f1 = [0.978, 0.979, 0.984]
    ax = axes[0]
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, sev_f1, w, label="severity F1", color="#4C78A8")
    ax.bar(x + w/2, med_f1, w, label="medication F1", color="#F58518")
    for i,(a,b) in enumerate(zip(sev_f1,med_f1)):
        ax.text(i-w/2, a+0.003, f"{a:.3f}", ha="center", fontsize=7)
        ax.text(i+w/2, b+0.003, f"{b:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["0 (no drop)","0.5 (standard)","1 (all missing)"])
    ax.set_ylim(0.94, 1.0); ax.set_ylabel("window-level F1")
    ax.set_title("(a) Effect of unconditional token probability")
    ax.legend(loc="lower right", fontsize=8)

    # (b) 跨队列标签缺失：med 头仅 BMCLab 有标签（T-SDU-PD 已从该面板移除）
    ax = axes[1]
    cohorts = ["BMCLab\n(med labeled)","PD-GaM","3DGait"]
    med_f1_cross = [0.741, 0, 0]
    sev_single = [0.963, 0.963, 0.995]  # 单队列 vs 池化
    sev_pool = [0.657, 0.401, 0.232]
    x = np.arange(3); w = 0.35
    ax.bar(x-w/2, sev_single, w, label="severity (single-cohort)", color="#54A24B")
    ax.bar(x+w/2, sev_pool, w, label="severity (pooled)", color="#E45756")
    ax.plot([0],[med_f1_cross[0]],"D",color="#B279A2",ms=6,label="medication ([MISSING] elsewhere)")
    for i in range(3):
        ax.text(i-w/2, sev_single[i]+0.01, f"{sev_single[i]:.2f}", ha="center", fontsize=7)
        ax.text(i+w/2, sev_pool[i]+0.01, f"{sev_pool[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(cohorts, fontsize=8)
    ax.set_ylim(0,1.08); ax.set_ylabel("severity F1")
    ax.set_title("(b) Missing labels across cohorts")
    ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Figure 3  Missing labels and conditional augmentation", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG, "fig7_missing_labels.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


# ==================== 图 8：5.5 治疗响应轴与跨队列 ====================
def fig8():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # (a) 轴权重
    ax = axes[0,0]
    names = ["arm_swing","foot_lift","step_len_mean","stoop","cadence",
             "step_asym","step_time","step_w_mean"]
    vals  = [0.816,0.429,0.274,0.158,0.126,0.112,0.080,0.077]
    y = np.arange(len(names))
    ax.barh(y, vals, color="#4C78A8")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("weight (unit norm)")
    ax.set_title("(a) Frozen candidate response direction w")
    for i,v in enumerate(vals): ax.text(v+0.01,i,f"{v:+.3f}",va="center",fontsize=7)

    # (b) 严重度锚定森林图（三队列 DerSimonian-Laird 随机效应合并，不含 T-SDU-PD）
    ax = axes[0,1]
    cohorts = ["BMCLab","PD-GaM","3DGait","pooled"]
    beta = [-0.474,-0.338,-0.971,-0.563]
    lo   = [-0.661,-0.431,-1.268,-0.863]
    hi   = [-0.286,-0.245,-0.674,-0.264]
    y = np.arange(len(cohorts))
    for i,(b,l,h) in enumerate(zip(beta,lo,hi)):
        ax.plot([l,h],[i,i],"o-",color="#E45756" if i==3 else "#4C78A8",ms=5)
    ax.axvline(0,color="gray",ls="--",lw=1)
    ax.set_yticks(y); ax.set_yticklabels(cohorts, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("β (severity ~ direction score)")
    ax.set_title("(b) Clinical anchoring (95% CI)")

    # (c) 检出率随阈值（p6_metrology.log）
    ax = axes[1,0]
    thr = [0.0,0.25,0.5,0.8,1.0]
    axis_det = [78.9,63.2,42.1,36.8,31.6]
    updrs_det = [36.8]*5
    ax.plot(thr,axis_det,"o-",label="candidate direction",color="#54A24B")
    ax.plot(thr,updrs_det,"s--",label="UPDRS",color="#E45756")
    ax.fill_between(thr,axis_det,updrs_det,alpha=0.15,color="#54A24B")
    ax.set_xlabel("threshold (z)"); ax.set_ylabel("paired detection (%)")
    ax.set_title("(c) Detection rate (McNemar p=0.021 at 0)")
    ax.legend(fontsize=8)

    # (d) 跨队列 LODO（p4_lodo_50ep.log，仅展示三个严重度队列；数值来自原四队列留一协议）
    ax = axes[1,1]
    hold = ["BMCLab","PD-GaM","3DGait"]
    base = [0.4162,0.3494,0.2781]
    dann = [0.4756,0.3353,0.2527]
    single = [0.996,0.963,0.994]
    x=np.arange(3); w=0.35
    ax.bar(x-w/2,base,w,label="LODO base",color="#72B7B2")
    ax.bar(x+w/2,dann,w,label="LODO + DANN",color="#F58518")
    for i in range(3):
        ax.text(i-w/2,base[i]+0.01,f"{base[i]:.2f}",ha="center",fontsize=7)
        ax.text(i+w/2,dann[i]+0.01,f"{dann[i]:.2f}",ha="center",fontsize=7)
    ax.axhline(0.96,color="#4C78A8",ls=":",lw=1.2,label="single-cohort ≈0.96")
    ax.set_xticks(x); ax.set_xticklabels(hold,fontsize=8)
    ax.set_ylabel("severity F1"); ax.set_ylim(0,1.05)
    ax.set_title("(d) Cross-cohort LODO (DANN helps only BMCLab)")
    ax.legend(fontsize=7)
    fig.suptitle("Figure 5  Candidate response direction and cross-cohort generalization", fontweight="bold")
    fig.tight_layout()
    out=os.path.join(FIG,"fig8_axis_crosscohort.png")
    fig.savefig(out,bbox_inches="tight"); plt.close(fig)
    print("saved",out)


# ==================== 图 9：5.6 计算效率 ====================
def fig9():
    fig, axes = plt.subplots(1,2,figsize=(10,3.6))

    # (a) 训练墙钟时间（cuda_rerun 实测，单卡 4080S）
    ax=axes[0]
    labels=["Ours\n6fold","Ours\nLOSO","no-diff\n6fold","no-diff\nLOSO","MixSTE\nall","GaitForeMer\nall"]
    mins=[247/60,924/60,147/60,446/60,4031/60,3507/60]
    colors=["#4C78A8","#4C78A8","#72B7B2","#72B7B2","#E45756","#E45756"]
    y=np.arange(len(labels))
    ax.barh(y,mins,color=colors)
    ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("wall-clock time (min, RTX 4080 SUPER)")
    ax.set_title("(a) Training cost (50 epochs, CUDA)")
    for i,v in enumerate(mins): ax.text(v+0.4,i,f"{v:.1f}",va="center",fontsize=7)

    # (b) 参数与推理成本
    ax=axes[1]
    methods=["Shared encoder","Diffusion backbone","Task heads","Total"]
    params=[1.55e6,0.72e6,1.3e3,2.29e6]
    x=np.arange(len(methods))
    ax.bar(x,params,color=["#4C78A8","#54A24B","#F58518","#9C755F"])
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(methods,fontsize=8,rotation=15)
    ax.set_ylabel("parameters (log scale)")
    ax.set_title("(b) Model size — 50-step DDIM ≈1.1×10⁸ MACs/window")
    for i,v in enumerate(params): ax.text(i,v*1.3,f"{v/1e6:.2f}M" if v>1e5 else "1.3k",ha="center",fontsize=7)
    fig.suptitle("Figure 6  Computational efficiency",fontweight="bold")
    fig.tight_layout()
    out=os.path.join(FIG,"fig9_efficiency.png")
    fig.savefig(out,bbox_inches="tight"); plt.close(fig)
    print("saved",out)


if __name__=="__main__":
    fig7(); fig8(); fig9()
