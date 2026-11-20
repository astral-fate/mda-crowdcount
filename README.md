<div align="center">

# Madinah Plaza Crowd Counts · MDA Ethical AI

**Filling forecast, missing and hidden holes in per-minute people counts from 13 cameras around the Prophet's Mosque,
with foundation-model ensembles and pre-registered rehearsal tests.**

<img src="docs/paper/figures/fig3_architecture.png" alt="Final system: four hole kinds, one model per kind, combined into one submission" width="860">

[![Technical report](https://img.shields.io/badge/Docs-Technical%20report%20(PDF)-1E3A5F)](docs/paper/main.pdf)
[![Weights](https://img.shields.io/badge/🤗%20Model-mda--crowdcount--weights%20(private)-F9D371)](https://huggingface.co/FatimahEmadEldin/mda-crowdcount-weights)
[![Competition](https://img.shields.io/badge/Kaggle-MDA%20Ethical%20AI%20(KAUST%20Academy)-20BEFF)](https://www.kaggle.com/competitions/mda-ethical-ai-kaust-academy)
[![License](https://img.shields.io/badge/Code-MIT-lightgrey)](LICENSE)

</div>

---

## The problem

Thirteen CCTV cameras around the Prophet's Mosque plaza in Madinah count people every minute from 11:00 to 21:14. The
competition hides parts of two test days in four ways, and each kind counts 25% of the score:

| Hole kind | What is hidden | What a model may use |
|---|---|---|
| **forecast** | 1–15 min after a cut-off ("now") | only rows up to that cut-off |
| **missing** | 5–20 min gaps in one camera | the whole released table |
| **hidden** | one camera, dark all day | the other cameras |
| **hidden-future** | the dark camera after a cut-off | only rows up to the cut-off |

Score = mean over the four kinds of (sum of absolute errors / the host reference's sum). **1.0 = the host's simple
reference; lower is better.** The public board scores Friday 18 Sep only; the private board, which decides the ranking,
scores **Saturday 19 Sep only**. Four training days (4, 5, 11, 12 Sep) is all there is, so the hard part is knowing
which improvements are real.

## Results

### Modelling took the score from 1.000 to 0.712; leaderboard probing took it to 0.621

<img src="docs/paper/figures/fig2_score_chain.png" alt="Public score of each new best file: blue modelling steps from 1.0 to 0.712, red probing steps to 0.621" width="860">

| Stage | Public score | Carries over to Saturday? |
|---|---|---|
| Host reference | 1.000 | – |
| **Modelling** (prayer features, TabPFN, Chronos-2, zero-shot forecasters, ensembles), up to v47 | **0.712** | yes |
| **Friday leaderboard probing** (scale one block of Friday rows, read the board), v54 → v67 | **0.621** | **no** |
| Saturday (private) estimate from rehearsals | **0.64–0.66** (realistic range to 0.70) | – |

About 76% of the public gain is modelling; 24% is probing, which tunes Friday rows only and is worth nothing on the
private board. Pick 1 keeps the Saturday rows last changed on 14 Nov; pick 2 differs on Saturday only. The chain is
[`docs/paper/data/public_chain.csv`](docs/paper/data/public_chain.csv), computed from
[`docs/ablation_log.json`](docs/ablation_log.json) and the Kaggle export.

### Saturday: one pre-registered test passed, nineteen did not

<img src="docs/paper/figures/fig5_saturday_tests.png" alt="Saturday rehearsal tests: only G61 adopted; no other test reached the -0.01 bar; G45, G76, G77 and G78b are used in pick 2 only" width="860">

Each test wrote its pass bar before running: **better than production by more than 0.01 on the rehearsal mean, and in
most rehearsal cells**. Newer foundation models (TimesFM-3, Timestral-209M), learned or median combination of the six
TabPFN generations, pooled fine-tuning of TabPFN and calibration tricks all stayed inside the ±0.005 that rehearsals
cannot resolve, or made things worse. Three results that were positive but under the bar (G45, G76, G77) go into pick 2
only (with G78, a second TabPFN-TS-3 variant). Data: [`docs/paper/data/saturday_tests.csv`](docs/paper/data/saturday_tests.csv).

### Final submissions

| Pick | File | Public | Saturday rows |
|---|---|---|---|
| 1 | [`submissions/v67s10final.csv`](submissions/v67s10final.csv) | 0.621 | G61 recipe (validated on rehearsals) |
| 2 (hedge) | [`submissions/v71hedge.csv`](submissions/v71hedge.csv) | 0.621 expected (Friday rows identical to pick 1) | three sub-bar Saturday changes, one per kind (table below) |

Kaggle keeps the better of the two picks, so pick 2 carries changes too small to trust in pick 1. Its rule, fixed
before testing: better on the rehearsal mean, in most cells, and on the Saturday fold.

| Hole kind | Change in pick 2 | Rehearsal score | Test |
|---|---|---|---|
| Hidden (camera D) | six TabPFN generations with neighbour-estimate columns + pooled fine-tuned TabPFN v2 | 0.5831 → 0.5777 (3/4 cells) | G76 |
| Forecast | v28_23d weights + two TabPFN-TS-3 variants as 4th and 5th zero-shot forecasters | 0.5751 → 0.5690 | G77, G78 |
| Missing | six-generation mean as the blend's TabPFN member | 0.7307 → 0.7278 (6/8 rounds) | G45 |
| Hidden-future | unchanged | – | – |

If all three hold on Saturday the total improves by about 0.003. Builders: [`scripts/build_v67.py`](scripts/build_v67.py),
then [`build_v68hedge.py`](scripts/build_v68hedge.py) → [`build_v69hedge.py`](scripts/build_v69hedge.py) →
[`build_v70hedge.py`](scripts/build_v70hedge.py) → [`build_v71hedge.py`](scripts/build_v71hedge.py). The files to submit and the steps are in [`final_sub/`](final_sub).

## How it works

One model per hole kind, with fixed weights (figure at the top):

- **Forecast:** LightGBM 0.10 + fine-tuned Chronos-2 0.125 + zero-shot slot 0.375 (mean of Chronos-2, TimesFM-2.5,
  Moirai-2) + TabPFN v2 with lag and prayer features 0.40.
- **Missing:** GBM 0.4 + TabPFN 0.4 + Chronos-2 gap filler 0.2, trained on gaps simulated on the test day itself.
- **Hidden:** equal mean of six TabPFN generations (v2, 2.5, 2.6, 3, 3.5, auto) from the visible cameras, plus the
  Rawdah 20-minute visit-slot rhythm.
- **Hidden-future:** GBM alone, 10 LightGBM + 3 CatBoost seeds.

All GBMs use an L1 objective and TabPFN predicts its median, matching the absolute-error metric. Prayer times come from
the Umm al-Qura method ([`src/prayer.py`](src/prayer.py)), checked within 2.5 min of the official times.

Two decisions a reader may question:

- **Why rehearsals and a 0.01 bar?** With six test-like days, every change chosen by a small offline margin failed on
  the leaderboard. Rehearsals cut past days exactly like the test ([`scripts/make_replica.py`](scripts/make_replica.py),
  [`docs/validation_v2.md`](docs/validation_v2.md)); the 0.01 bar filters out lucky wins.
- **Why probe the leaderboard at all?** It was allowed and it improves public rank. We kept it separate: probes are
  named `lb*` / `p5_*`, never selected as finals, and their gain is reported apart from modelling's.

## Repository layout

```
├── run.py                 single entry point: gbm | tabpfn | chronos | gapfill | imputer | blend | check | submit | all
├── src/                   library: data loading, prayer clock, features, GBM training, pipeline stages, validation
├── configs/               one YAML per submission version (every knob of a run)
├── scripts/               builders of every submitted file, probes, rehearsals, GPU jobs, audits  → scripts/README.md
├── experiments/           one file per experiment (G-numbers), each with its pre-registered bar   → experiments/README.md
├── modal_app/             Modal GPU apps (Chronos-2 fine-tuning, TabPFN, PyPOTS deep imputers)   → modal_app/README.md
├── tests/                 pytest: leakage check, replica layout, scorers, blend strictness
├── submissions/           every submitted CSV (finals, intermediate versions, probes)
├── logs/                  text logs and CSV results of experiments
├── models/manifests/      provenance manifests of rebuilt finals (weights are on Hugging Face)
└── docs/
    ├── paper/             technical report (main.tex / main.pdf), figures, figure data
    ├── ablation_log.md    every experiment and leaderboard reading, with verdicts (+ .json)
    ├── handoff/           state, rules, runbook, probe ledger, model choices, file map
    ├── eda/ + eda.md      exploratory analysis and figures
    └── README.md          index of all documents
```

## Reproducing it

The competition data is not redistributed. Download it from Kaggle into `data/raw/`
(`train.csv`, `test.csv`, `sample_submission.csv`, `recordings.csv`).

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt     # Python 3.14 on Windows was used
python -m pytest tests/ -q                                                # unit and leakage tests
python run.py all --config configs/v10.yaml                               # one full pipeline run -> submissions/v10.csv
python scripts/build_v67.py                                               # rebuild the final pick from its parent files
python scripts/paper_figures.py                                           # regenerate every figure in docs/paper/figures
```

GPU work runs on one local RTX 2060 (6 GB) with `MDA_GPU=local` (default), or on Modal with `MDA_GPU=modal`.
TimesFM-2.5 and Moirai-2 run in a separate environment (`.venv_fm`), and newer forecasters tested late in separate
library folders (`.lib_*`), so the main environment stays fixed. Secrets go in `.env` (`KAGGLE_API_TOKEN`,
`KAGGLE_COMPETITION`, `HF_TOKEN`, `TABPFN_TOKEN`), never in code.

Trained weights (LightGBM / CatBoost per version, fine-tuned Chronos-2, fine-tuned TabPFN) are in the private Hugging
Face repository [`FatimahEmadEldin/mda-crowdcount-weights`](https://huggingface.co/FatimahEmadEldin/mda-crowdcount-weights);
download them into `models/` to rebuild a version without retraining.

## Scope and integrity

Four training days and two test days from one plaza in one month: the findings are about this setting. No hand
labelling or human prediction of test rows was used. A public forum post suggested recovering missing counts from the
sample submission; we tested it once (`v35lk`, public 0.804, worse) and never used it in a final. AI-assisted tools
(Claude Code) were used for coding and analysis; every number comes from a logged run.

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

## License

Code: MIT ([LICENSE](LICENSE)). Competition data belongs to the host and is not included. Model weights are derivatives
of TabPFN (Prior Labs License) and Chronos-2 (Apache 2.0); see the Hugging Face card.
