# -*- coding: utf-8 -*-
"""图 5 用：用主模型 checkpoint 生成真实条件样本 + 反事实切片。

checkpoint results/p3_bmclab_model.pt = MultiTaskDiffusion（2,290,542 参数），
即本文主方法。用任务级条件 + 50 步 DDIM(qsample) 采样：
  (a) 剂量反应：按 severity 0/1/2（BMCLab 只有三级；score 3 仅 PD-GaM 有）分别生成；
  (b) 流形覆盖：生成样本与真实窗口的 15 维特征 PCA；
  (c) 反事实切片：固定 severity，只翻转 medication，配对差的分布；
  (d) 物理合理性：骨长漂移、足部穿透、踝高步态周期曲线。

为诚实，生成条件只用训练受试者的统计量；评估在官方 fixed split 的 eval 受试者上做。
输出 results/fig5_data.npz。
"""
import os
import pickle
import numpy as np
import torch

from train_p1 import (PROC, DEVICE, MultiTaskDiffusion, qsample, fold_file)

CKPT = os.path.join(os.path.dirname(__file__), "results", "p3_bmclab_model.pt")
OUT = os.path.join(os.path.dirname(__file__), "results", "fig5_data.npz")

FEAT_NAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing", "eMoS_min",
              "eMoS_std", "stride_cv", "step_asym", "head_range"]
# 图中展示的四个强相关量
SHOW = ["step_len_mean", "arm_swing", "foot_lift", "speed"]
SHOW_IDX = [FEAT_NAMES.index(n) for n in SHOW]


# 复用与预处理完全一致的 15 维描述量函数
from _feat_block import compute_features

FEAT_NAMES = ["cadence", "step_len_mean", "step_len_std", "step_w_mean", "step_w_std",
              "step_time", "speed", "foot_lift", "stoop", "arm_swing", "eMoS_min",
              "eMoS_std", "stride_cv", "step_asym", "head_range"]
SHOW = ["step_len_mean", "arm_swing", "foot_lift", "speed"]
SHOW_IDX = [FEAT_NAMES.index(n) for n in SHOW]


def main():
    np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    d = np.load(os.path.join(PROC, "BMCLab.npz"))
    joints, sev, med, feat, subj = d["joints"], d["severity"], d["medication"], d["feat"], d["subject"]
    FIXED = os.path.join(os.path.dirname(PROC), "folds", "UPDRS_Datasets", "BMCLab_fixed.pkl")
    folds = pickle.load(open(FIXED, "rb"))[1]
    tr = np.isin(subj, np.array(folds["train"], dtype=str))
    te = np.isin(subj, np.array(folds["eval"], dtype=str))
    print(f"train {tr.sum()} eval {te.sum()}", flush=True)

    flat = int(np.prod(joints.shape[1:]))
    jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
    fm = feat[tr].mean(0); fs = feat[tr].std(0) + 1e-5
    X = (joints.reshape(len(joints), -1) - jm) / js
    Fn = (feat - fm) / fs

    model = MultiTaskDiffusion(xdim=flat).to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=False), strict=False)
    model.eval()

    def gen(sev_codes, med_codes, feat_codes):
        """用三任务码构造条件，50 步 DDIM 采样。z 用对应码构造而不是真实窗口编码。"""
        s = torch.tensor(sev_codes, dtype=torch.long, device=DEVICE)
        m = torch.tensor(med_codes, dtype=torch.long, device=DEVICE)
        f = torch.tensor(feat_codes, dtype=torch.float32, device=DEVICE)
        # 条件：用语义码 + 零 z（避免泄漏 x0），p_drop=0
        z = torch.zeros(len(s), 64, device=DEVICE)
        with torch.no_grad():
            cond = model.condition(z, s, m, f, p_drop=0.0, training=False)
            xT = torch.randn(len(s), flat, device=DEVICE)
            xg = qsample(model, xT, cond, steps=50)
        j = xg.cpu().numpy().reshape(-1, 30, 17, 3) * js.reshape(30, 17, 3) + jm.reshape(30, 17, 3)
        return j - j[:, 0:1]

    rng = np.random.default_rng(0)
    # (a) 剂量反应：每档严重度 300 窗，特征码用训练折该类均值 + 小抖动
    gen_by_sev, real_by_sev = {}, {}
    for sv in [0, 1, 2]:
        tr_s = tr & (sev == sv)
        fcode = Fn[tr_s].mean(0)
        codes = np.tile(fcode, (300, 1)) + rng.normal(0, 0.05, (300, 15))
        jg = gen(np.full(300, sv), np.full(300, 0), codes)
        gen_by_sev[sv] = np.stack([compute_features(x) for x in jg])
        real_by_sev[sv] = feat[te & (sev == sv)]

    # (c) 反事实切片：固定严重度，翻转 medication；特征码取训练折同类均值
    cf_on, cf_off, cf_real_off, cf_real_on = {}, {}, {}, {}
    for sv in [0, 1, 2]:
        tr_s = tr & (sev == sv)
        fcode = Fn[tr_s].mean(0)
        codes = np.tile(fcode, (120, 1)) + rng.normal(0, 0.05, (120, 15))
        cf_on[sv] = np.stack([compute_features(x) for x in gen(np.full(120, sv), np.zeros(120, dtype=int), codes)])
        cf_off[sv] = np.stack([compute_features(x) for x in gen(np.full(120, sv), np.ones(120, dtype=int), codes)])
        r_off = feat[tr_s & (med == 1)]; r_on = feat[tr_s & (med == 0)]
        cf_real_off[sv] = r_off.mean(0) if len(r_off) else np.zeros(15)
        cf_real_on[sv] = r_on.mean(0) if len(r_on) else np.zeros(15)

    # (b) 流形覆盖：生成样本（各严重度混合）与真实 eval 的特征
    gen_all = np.concatenate([gen_by_sev[s] for s in (0, 1, 2)])
    gen_sev = np.concatenate([np.full(len(gen_by_sev[s]), s) for s in (0, 1, 2)])
    real_all = feat[te]

    # (d) 物理合理性：真实与生成窗的踝高曲线 + 骨长漂移
    idx_real = np.where(te)[0][:300]
    j_real = joints[idx_real]
    j_gen = np.concatenate([gen(np.full(120, sv), np.zeros(120, dtype=int),
                                np.tile(Fn[tr & (sev == sv)].mean(0), (120, 1)))
                            for sv in (0, 1, 2)])[:300]
    # 统一单位（回原始尺度）
    def to_raw(jn):
        return jn * js.reshape(1, 30, 17, 3) + jm.reshape(1, 30, 17, 3)
    jr = j_real
    jg = to_raw(j_gen)

    def ankle_curve(jj):
        # 归一化：骨盆(关节0)为原点，取左右踝(关节3/6)平均高度，按周期相位折叠
        pel = jj[:, :, 0:1, :]            # [B,30,1,3]
        z = jj - pel
        a = z[:, :, [3, 6], 1].mean(2)    # [B,30]
        out = []
        for w in a:
            ph = (np.arange(30) - np.argmin(w[:15])) % 30
            out.append(w[np.argsort(ph)])
        return np.stack(out)

    ar, ag = ankle_curve(jr), ankle_curve(jg)
    # 骨长漂移（大腿+小腿长度相对中位数的偏差）
    def bone_drift(jj):
        L0 = np.linalg.norm(jj[:, :, 0] - jj[:, :, 3], axis=-1) + np.linalg.norm(jj[:, :, 0] - jj[:, :, 6], axis=-1)
        return np.abs(L0 - np.median(L0, axis=1, keepdims=True)).ravel()
    dr, dg = bone_drift(jr), bone_drift(jg)

    np.savez(OUT,
             gen_by_sev_0=gen_by_sev[0], gen_by_sev_1=gen_by_sev[1], gen_by_sev_2=gen_by_sev[2],
             real_by_sev_0=real_by_sev[0], real_by_sev_1=real_by_sev[1], real_by_sev_2=real_by_sev[2],
             gen_all=gen_all, gen_sev=gen_sev, real_all=real_all,
             cf_on_0=cf_on[0], cf_off_0=cf_off[0], cf_on_1=cf_on[1], cf_off_1=cf_off[1],
             cf_on_2=cf_on[2], cf_off_2=cf_off[2],
             cf_real_off=np.stack([cf_real_off[s] for s in (0, 1, 2)]),
             cf_real_on=np.stack([cf_real_on[s] for s in (0, 1, 2)]),
             ankle_real=ar, ankle_gen=ag, bone_real=dr, bone_gen=dg,
             feat_names=np.array(FEAT_NAMES), show_idx=np.array(SHOW_IDX))
    print("saved", OUT, flush=True)
    for sv in (0, 1, 2):
        print(f"  sev{sv}: gen n={len(gen_by_sev[sv])} real n={len(real_by_sev[sv])} "
              f"step_len gen={gen_by_sev[sv][:,1].mean():.2f} real={real_by_sev[sv][:,1].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
