# CARE-PD 三任务扩散实验代码

当前实现对应 `三任务扩散模型组合方案.md` 的 P1：UPDRS-gait 严重度（分类）+ 服药状态 ON/OFF（分类）+ 15 维步态特征（回归）。

## 文件

- `build_smpl_assets.py`：从 SMPL_NEUTRAL.pkl 与 CARE-PD 官方 `J_regressor_h36m_correct.npy` 导出纯 numpy 资产；生成 `body_models/smpl/SMPL_NEUTRAL.pkl`（无 chumpy 依赖，供 smplx 读取）。
- `preprocess_carepd.py`：canonical SMPL pickle → 30fps、30 帧窗口、h36m 17 关节、三任务标签与 15 维特征，输出 `data/CARE-PD/processed/<cohort>.npz`。
- `train_p1.py`：共享时空编码器 + 任务条件融合 + DDPM 去噪骨干 + 三任务头；按官方按受试者 fold 评估。

## 关键口径

- 分类：Acc / F1 / Kappa（严重度 macro-F1，服药 OFF 为阳性类）。
- 回归：MAE / Spearman’s ρ（训练折统计量 z-score 后逐维计算再平均）。
- 聚合：窗级预测 → walk 多数投票 → 受试者级；回归取均值。
- 划分：官方 folds（`*_6fold_participants.pkl` 或 `*_Nfold_participants.pkl` LOSO），同受试者所有窗口同折。
- 条件：扩散条件来自模型自身预测的任务语义 code，**不喂测试集真实标签/特征**。

## 运行

```bash
# 1. 预处理（CPU 即可；需 smplx）
python preprocess_carepd.py --cohorts PD-GaM BMCLab 3DGait T-SDU-PD E-LC KUL-DT-T

# 2. 训练（需带 CUDA 的 Python 环境）
python -u train_p1.py --cohorts BMCLab --folds 6fold --epochs 20 --bs 32

# 单任务/消融基线：把不用的任务权重设为 0
python -u train_p1.py --cohorts BMCLab --folds 6fold --epochs 20 --w-sev 1 --w-med 0 --w-feat 0
```

## 已验证

- SMPL → h36m 17 关节转换可用（零姿态人体高度约 1.60 m）。
- PD-GaM：20,130 窗；严重度 0/1/2/3 = 6828/7516/5426/360。
- BMCLab：4,502 窗；严重度 0/1/2 = 1417/1466/1619；ON/OFF = 2127/2375。
- 1 epoch 冒烟（BMCLab 6-Fold）：severity Acc 0.739 / F1 0.730 / κ 0.595；medication Acc 0.652 / F1 0.667 / κ 0.378；features MAE 0.262 / ρ 0.542。
