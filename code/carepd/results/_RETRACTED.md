# results/ 目录审计标记（2026-12-03）

本目录同时存放**两种口径**的产物：训练折泄漏修复前的旧结果，与修复后的严格协议结果。
混放会让第三方（审稿人、合作者）误读，因此在此逐条标注。正文 3.7 节所述“受影响数字已从正文、图、表与补充材料中删除”，指的是稿件层面；**文件层面未删除**，保留供审计对照。

判定依据：泄漏版在 BMCLab 六折上的严重度 macro-F1 ≈ 0.98–1.00；修复后同配置为 0.597。两者相差 0.4 以上，可直接据此区分。

## 一、作废（训练折泄漏，数字不可引用）

| 文件 | 现象 | 处理 |
|---|---|---|
| `table1_3seed/table1_final.json` | `ours_6fold` / `ours_loso` 的 sev_f1 为 0.992 / 0.997；其余 baseline 行（rf / mixste / enc_6fold / enc_loso）为干净结果 | **仅 `ours_*` 作废**；baseline 与 `enc_*`（去扩散）行可用 |
| `table2_3seed/table2_final.json` | `ours_*` 三队列 0.992 / 0.954 / 0.996 | 整体作废 |
| `table3_final.json` | 全部 0.98–0.99 | 整体作废 |
| `table3_new/table3_pending_summary.json` 与同目录 `*.npz` | 全部 0.99 量级 | 整体作废 |
| `table3_new_buggy/`、`table3_new_LEAKED_BACKUP/`、`table3_pending_logs/`、`table3_seeds/` | 同上 | 整体作废 |
| `cuda_rerun/ours_bm_*.log`、`cuda_rerun/_orch_ours.log` | severity_window 0.996–0.999 | 整体作废 |
| `p9_conv50_bmclab_seed0.log`、`p10_*_multitask_*.log`、`p11_*_loso50_*.log` | 0.99 量级 | 整体作废 |

## 二、口径被替代（非泄漏，但区间与正文不一致）

| 文件 | 现象 | 替代 |
|---|---|---|
| `axis_stability_iccci.json` | 旧 bootstrap 实现（差向量行序受 `PYTHONHASHSEED` 影响）：SRM 0.86 [0.474, 1.322]、检出率 0.842、arm_swing [0.577, 0.919] | `metrology_extra.json`（受试者按 sorted 顺序重算）：SRM 0.839 [0.546, 1.251]、arm_swing [0.512, 0.921]、余弦 0.954 [0.725, 0.991]。**正文一律用后者** |

## 三、正文当前引用的权威产物

| 指标 | 文件 |
|---|---|
| 六折三任务窗级指标（0.599 / 0.597 / 0.399 / 0.534 / 0.557 / 0.065 / 0.561 / 0.437） | `preds_BMCLab_6fold_seed{0,1,2}.npz`（可逐项复算） |
| 去扩散变体 | `enc_only_3task_BMCLab_6fold_seed*.npz`、`enc_only_3task_BMCLab_loso_seed*.npz` |
| ICC / SEM / MDC95 / Bland–Altman / SRM / AUC | `metrology.json`、`axis_stability_iccci.json`（仅 ICC(1,1) 部分） |
| 轴 bootstrap、SRM 比值区间、留一敏感性 | `metrology_extra.json`、`axis_cos_boot.npy` |
| 3DGait 修复口径（0.243 / κ −0.015） | `rerun_table2_3dgait_6fold.log`（3 个 seed 块） |
| 跨队列适配（0.287→0.386；0.365→0.348） | `adapt_baselines.json`（`summary` 段） |

## 四、尚未落盘、需补跑的项

以下数字目前在正文中**没有可核对的结果文件**，建议补跑后写入 `results/metrics_final.json`：

1. 三队列锚定斜率（−0.474 / −0.338 / −0.971）与 DL 合并（−0.563，I²=87.8%）——现仅硬编码于 `make_m7_figures.py:154`；
2. LOSO 行（0.531 / 0.524 / 0.294 / 0.549 / 0.588 / 0.091 / 0.616 / 0.447）；
3. 表 6 消融（参照 0.585±0.011，及各变体）；
4. 计算开销（4.1 / 15.4 / 2.5 / 7.4 min，2.29 M 参数，1.1×10⁸ 乘加）。
