---
license: other
license_name: mixed-see-card
tags: [time-series, crowd-counting, forecasting, imputation, tabpfn, chronos, lightgbm, catboost, kaggle]
private: true
---
<div align="center">

# Madinah Plaza Crowd Counts · trained weights

**Every model trained for the Kaggle competition *MDA Ethical AI (KAUST Academy)*: LightGBM / CatBoost per hole kind,
fine-tuned Chronos-2 forecasters and gap fillers, and fine-tuned TabPFN.**

[![Code](https://img.shields.io/badge/GitHub-astral--fate%2Fmda--crowdcount-181717)](https://github.com/astral-fate/mda-crowdcount)
[![Report](https://img.shields.io/badge/Docs-Technical%20report%20(PDF)-1E3A5F)](https://github.com/astral-fate/mda-crowdcount/blob/main/docs/paper/main.pdf)

</div>

## What these models do

Thirteen cameras around the Prophet's Mosque plaza in Madinah count people every minute. The competition hides four
kinds of holes on two test days: **forecast** (1-15 min after a cut-off), **missing** (5-20 min gaps), **hidden** (a
camera dark all day) and **hidden-future** (that camera after a cut-off). Score = mean over kinds of MAE / host-reference
MAE; 1.0 = reference, lower is better.

| Hole kind | Production model (weights in this repo) |
|---|---|
| forecast | LightGBM .10 + fine-tuned Chronos-2 `chronos2_ft/ft_mixup*` .125 + zero-shot slot .375 + TabPFN v2 .40 |
| missing | GBM `models/<version>/` .4 + TabPFN .4 + Chronos-2 gap filler `chronos2_ft/imp_v1` .2 |
| hidden | equal mean of six TabPFN generations (pretrained, no fine-tuning) + Rawdah slot rhythm |
| hidden-future | GBM alone: 10 LightGBM + 3 CatBoost seeds (`models/<version>/`) |

Public leaderboard (Friday): modelling 1.000 -> **0.712**; with Friday leaderboard probing **0.621** (final picks
`v67s10final`, `v71hedge`). Private (Saturday) estimate from rehearsals: **0.64-0.66**. Full story, code and experiment
log: the GitHub repository above.

## Loading

```python
from huggingface_hub import snapshot_download
path = snapshot_download("FatimahEmadEldin/mda-crowdcount-weights", allow_patterns=["chronos2_ft/ft_mixup/*"])

from chronos import Chronos2Pipeline                      # chronos-forecasting >= 2.3
pipe = Chronos2Pipeline.from_pretrained(f"{path}/chronos2_ft/ft_mixup/20260919_1100")   # Saturday-day run

# GBM members: one LightGBM text model (*_lgbN.txt) / CatBoost model (*.cbm) per kind, day and seed
snapshot_download("FatimahEmadEldin/mda-crowdcount-weights", allow_patterns=["models/v10/*"], local_dir=".")
# then, from the GitHub repo:  python run.py gbm --config configs/v10.yaml --infer
```

The final picks (`v67s10final`, `v71hedge`) are not retrained models: they are assembled from earlier versions'
prediction files by `scripts/build_v67.py` / `scripts/build_v68hedge.py` → `build_v69hedge.py` → `build_v70hedge.py` → `build_v71hedge.py` (their `models/<name>/` folders hold only the
format check).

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
  member next to the six TabPFN generations it gained only 0.0024 (bar 0.01) -> not used in pick 1.
  `<rehearsal>.pkl` = its rehearsal predictions (log1p).
- `tabpfn_ft_g68/ckpt_v69_Sat/` — the same fine-tune run for the REAL Saturday (19 Sep; pool of 17,597 rows, Saturday
  camera D never in it): `checkpoint_17K_best.pth` and `final_state_dict.pt`. It is the 7th member of the Saturday
  camera D hidden rows of the hedge pick `v71hedge` (built in the `v69hedge` step) (experiment G76: 0.5777 vs 0.5831 on rehearsals, below the 0.01
  bar, so pick 2 only). Built by `scripts/build_v69hedge.py`.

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

## Citation

```bibtex
@techreport{emadeldin2026madinahcrowd,
  title  = {Filling the Gaps in Madinah Plaza Crowd Counts: Foundation-Model Ensembles,
            Pre-registered Rehearsals, and an Honest Account of Leaderboard Probing},
  author = {Emad Eldin, Fatimah},
  year   = {2026},
  note   = {MDA Ethical AI Competition (KAUST Academy), Kaggle}
}
```
