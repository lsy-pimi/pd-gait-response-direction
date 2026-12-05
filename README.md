# Analysis code for "The Reliability and Validity of Candidate Dopaminergic Gait-Response Direction in Parkinson's Disease: A Preliminary Clinimetric Evaluation"

This repository contains the analysis code, the subject-level split files, the scripts that generate all figures and tables, and the result files behind every number reported in the manuscript and its Supplementary Material. Raw motion-capture recordings are not redistributed here; see *Data* below.

> The evaluation is preliminary. The direction was derived and evaluated within a single multi-cohort collection (CARE-PD) with subject-level splits, and no fully external, independent cohort was available. Please read the manuscript's limitations before using these results.

## Repository layout

```
code/carepd/                 analysis pipeline (Python)
  preprocess_carepd.py       CARE-PD SMPL pickles -> 30 Hz 17-joint windows (per-cohort npz)
  train_p1.py, train_p2.py   conditional diffusion platform: single-cohort and cross-cohort training
  p5_treatment_axis.py       derivation of the direction (axis weights from within-subject ON-OFF change)
  p6_metrology.py            reliability (ICC, SEM, MDC95), paired detection, threshold sensitivity
  metrology_extra.py         subject-level bootstrap of the weights, leave-one-subject-out, SRM bootstrap CI
  anchor_regression.py       anchor-based validity (standardised regression on UPDRS gait score, random-effects pooling)
  descriptor_responsiveness.py, sensitivity_zero_windows.py   per-descriptor responsiveness; computable-window sensitivity
  adapt_baselines.py, baselines_*.py, baseline_*.py           comparison and baseline models
  table*_collect*.py, summarize_results.py                    tables
  make_*.py, run_gp_fig*.py, gen_fig*.py                      earlier figure versions and figure numbers
  results/                   result files, run logs and the retraction list (see below)
  README_legacy.md           original working notes (Chinese)
code/figures/                figure scripts
  make_fig1_overview.py, make_fig2_concept_direction.py, make_fig3_direction.py   the submitted Fig. 1-3
  make_fig4_7.py             earlier 4-figure composite (Fig. 4-7 of the previous layout); the submitted
                             Fig. 4 re-arranges its responsiveness and robustness panels
  make_figH1_boundaries.py   earlier Supplementary Fig. H1, kept for audit (that section is no longer
                             part of the Supplementary Material)
figures/                     the four figures as submitted (Fig. 1-4)
  previous_layout/           Fig. 5-7 and Supplementary Fig. H1 of the earlier 7-figure layout, kept for audit
splits/                      subject-level split files (fold -> train/eval subject IDs)
  UPDRS_Datasets/            BMCLab, PD-GaM, 3DGait, T-SDU-PD (official folds and the fixed folds used)
  Other_Datasets/            DNE, E-LC, KUL-DT-T, T-LTC, T-SDU
```

## Reading `code/carepd/results`

`results/_RETRACTED.md` (Chinese) lists, file by file, which result files come from an earlier protocol in which training-fold windows leaked into evaluation, which files were superseded by a corrected computation, and which files are the authoritative source for each number in the manuscript. Files marked as leaked or superseded are kept for audit only and must not be cited. The authoritative files include:

| Content | Files |
|---|---|
| Six-fold window-level predictions (3 seeds) | `preds_BMCLab_6fold_seed{0,1,2}.npz` |
| Encoder-only (no diffusion) predictions | `enc_only_3task_BMCLab_{6fold,loso}_seed{0,1,2}.npz` |
| Measurement properties | `metrology.json`, `metrology_extra.json` |
| Anchor-based validity, responsiveness, cross-site adaptation | `anchor.json`, `descriptor_responsiveness.json`, `adapt_baselines.json` |

## Setting up

Analysis code was run with Python 3.11 on a single NVIDIA GPU (CUDA 12.4); see `requirements.txt` for the package versions. Paths are resolved at run time by `code/carepd/paths.py`, which derives everything from the location of the script being run, so nothing has to be edited before running:

- **Data**: by default the scripts look for `data/CARE-PD/` in the repository itself or in the folder that contains the repository. To use another location, set `CAREPD_DATA_ROOT` to the directory that *contains* the `CARE-PD` folder.
- **Results and splits** are read from and written to `code/carepd/results`, `splits/` and `data/CARE-PD/processed`, all resolved relative to the repository root.
- **SMPL assets**: `build_smpl_assets.py` needs the SMPL neutral model and the h36m joint regressor; point `SMPL_MODEL_PKL` and `J_REGRESSOR_H36M` at your copies (defaults are in the system temp folder).
- Run logs under `code/carepd/results` were sanitised for release: machine-specific absolute paths appear as `<repo>`, `<local>` and `<python-env>`.
- Most docstrings and log messages are in Chinese.

To regenerate the figures from the committed result files:

```bash
cd code/figures
python make_fig1_overview.py ../figures/Fig1.png .svg .pdf   # Fig. 1 (schematic, no data needed)
python make_fig2_concept_direction.py ../figures/Fig2.png .svg   # Fig. 2 (schematic)
python make_fig3_direction.py ../figures/Fig3.png .svg           # Fig. 3
python make_fig4_7.py .png .svg .pdf   # earlier layout: writes fig4_reliability ... fig7_supplement
```

`make_fig4_7.py` reproduces the panels of the earlier Fig. 4-7; the submitted Fig. 4 uses the
same numbers (read from `code/carepd/results/*.json`) in a two-row layout. The files in
`figures/` are the versions embedded in the submitted manuscript.

## Data

The input data are the CARE-PD database (Adeli V, Klabučar I, Rajabi J, et al. CARE-PD: a multi-site anonymized clinical dataset for Parkinson's disease gait assessment. NeurIPS Datasets and Benchmarks Track, 2025), a public multi-centre 3D gait database for Parkinson's disease released under CC BY-NC 4.0. It is distributed by its authors under that licence and is therefore not included here. After obtaining it from the CARE-PD authors, place it under `data/CARE-PD/` and run `preprocess_carepd.py`. The split files in `splits/` contain only subject identifiers.

## Licence

The code in this repository is released under the MIT License (see `LICENSE`). It does not grant rights to the CARE-PD data or to the third-party baseline implementations that the scripts import (DiffuseGaitNet, GaitFormer, MixSTE, MAGF, SMPL); refer to their original licences.
