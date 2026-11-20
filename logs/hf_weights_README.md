---
license: other
license_name: mixed-see-card
tags: [time-series, crowd-counting, tabpfn, chronos, lightgbm, catboost, kaggle]
private: true
---
# MDA Ethical AI (KAUST Academy) crowd-count hole filling: trained weights backup

Private backup of every model trained for the Kaggle competition *MDA-Ethical-AI-KAUST-Academy* (per-minute people
counts from 13 cameras at the Prophet's Mosque plaza; fill forecast / missing / hidden / hidden-future holes).
Code, configs and the full experiment log (`docs/ablation_log.md`) live in the project folder, not here.

## Contents

| Folder | Size | |
|---|---|---|
| `chronos2_ft` | 114 files | 24622 MB |
| `models` | 1203 files | 1526 MB |
| `tabpfn_ft_g68` | 18 files | 1439 MB |

- `models/<version>/` — LightGBM (`*_lgbN.txt`) and CatBoost (`*.cbm`) models per hole kind, recording and camera,
  one folder per submission version (`v10`, `v67s10final`, probe folders `lb*` reuse the same recipes).
- `models/chronos_ckpt/ext/` — saved PREDICTIONS (pickles) of the Chronos-2 forecasters. No weights here.
- `chronos2_ft/<run>/<fold>/` — Chronos-2 fine-tuned checkpoints (`model.safetensors` + `config.json`, loadable with
  `Chronos2Pipeline.from_pretrained`), copied from the Modal volume `mda-chronos-io` (only each run's `final` folder;
  its `finetuned-ckpt` copy holds the same weights). `<fold>` = the test recording the run predicts
  (`20260918_1100` Friday, `20260919_1100` Saturday) or a rehearsal fold.
  - **Production forecaster members:** `ft_mixup`, `ft_mixup_s1`, `ft_mixup_s2`, `ft_mixup_s3` (TSMixup augmentation,
    prayer-time covariates, 4 seeds; the "FT Chronos" member of the forecast blend).
  - **Production missing-gap member:** `imp_v1` (two-way gap filler with the other cameras as covariates; one run per
    held-out day, never trained on that day; `chronos_ms_ft` = 0.2 of the missing blend, scripts/chronos_imputer.py).
  - Experiments (not in the final blends): `ft_v1`, `ft_steps3k`, `ft_lora` (LoRA adapter: `adapter_model.safetensors`
    + `adapter_config.json`, load on top of `amazon/chronos-2` with PEFT), `hid_v1*` / `hidf1*` (hidden-camera runs),
    `rep_base_s*` / `rep_mask_s*` / `rep_mv_s*` (long-context replication seeds, scripts/chronos_longctx.py).
- **Not on this repo (HF private-storage quota reached on 2026-11-20); kept on the project disk under
  `data/cache/modal_backup/`:** the Chronos-2 replication checkpoints `rep_mask_s3/20260912_1100`,
  `rep_mv_s0/(20260911, 20260912)_1100` and `rep_mv_s1/(20260911, 20260912)_1100`; the PyPOTS deep-imputation models
  (SAITS, BRITS, ImputeFormer from the `mda-deep-impute` volume); and the small task/prediction pickles at the root of
  the `mda-chronos-io` volume. All are experiments only; none is in any submission.
- `tabpfn_ft_g68/ckpt_<rehearsal>/` — TabPFN v2 fine-tuned on the pooled hidden-camera table of one camera D
  rehearsal (experiment G68): interval + best checkpoints (`tabpfn.finetuning` format) and `final_state_dict.pt`.
  Result (2026-11-20): fine-tuning lowered the pooled model 0.643 -> 0.615 on the 4 camera D rehearsals, but as a 7th
  member next to the six TabPFN generations it gained only 0.0024 (bar 0.01) -> NOT used in any submission.
  `<rehearsal>.pkl` = its rehearsal predictions (log1p).

## Licences and attribution (read before any reuse)

- **TabPFN** fine-tuned weights are derivatives of Prior Labs' TabPFN v2 and are subject to the
  [Prior Labs License](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) (Apache 2.0 with an attribution clause).
  **Built with TabPFN.** Hollmann et al., "Accurate predictions on small data with a tabular foundation model",
  *Nature* 637, 2025.
- **Chronos-2** fine-tuned checkpoints derive from `amazon/chronos-2` (Apache 2.0). Ansari et al., Amazon Science.
- **LightGBM / CatBoost** models are our own training output (libraries: MIT / Apache 2.0).
- **PyPOTS** models (`deep_impute/`) were trained with [PyPOTS](https://github.com/WenjieDu/PyPOTS) (BSD-3-Clause).
  Du et al., "PyPOTS: a Python toolkit for data mining on partially-observed time series", 2023.
- **Data:** competition data belongs to the competition host; these weights were trained on it and are kept private
  under the competition rules. Do not make this repo public without checking those rules.

Repo: `FatimahEmadEldin/mda-crowdcount-weights` (private).
