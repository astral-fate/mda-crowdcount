# Feature engineering from the EDA

Companion to [eda.md](eda.md). Every idea comes from an EDA finding; every result is held-out (a day is never in
its own training data). Bar for adoption: better pooled AND on at least 3 of 4 held-out days, with the two real
test days (all cameras) as the primary evidence.

## What the EDA found that matters for modelling

| finding (eda.md section) | consequence |
|---|---|
| The test week is 6-30% busier than the training week, per camera and changing through the day (7) | anything that learns a camera's absolute level from other days (hidden, hidden-future) under-predicts |
| The crowd peaks 35-45 min after the dhuhr / Jumu'ah / asr / isha adhan, before maghrib (4) | the 15-45 min post-prayer window is where all models fail most |
| Minute noise grows like sqrt(level); relative noise differs a lot per camera (6) | the floor for missing gaps is about 0.5; short gaps are near the floor already |
| No clear walking delays between cameras at minute resolution (5) | per-pair lead/lag features are unlikely to beat the fixed +/-5/10/20 windows |
| Cameras I-M are only released 14:00-17:30 and after 21:00 (3) | their forecast / missing holes sit in those windows; Chronos is the specialist there |
| TabPFN wins busy cameras, Chronos quiet/medium ones (8) | already used: the gated forecast expert |

## Experiments (GBM proxy: 3 LightGBM + CatBoost as in production)

| idea | result | adopted |
|---|---|---|
| **day-scale features** for hidden / hidden-future: each visible camera's log level minus its typical level at that time of day, their mean, and the hidden camera's typical level (`experiments/exp_dayscale.py`) | hidden: all cameras 0.778 -> 0.764 (09-18 better 0.880 -> 0.826, 09-19 worse 0.630 -> 0.675); hidden-future worse (0.639 -> 0.658) | no (mixed) |
| **same-week weighting** (the other day of the same week x3 in hidden-future training) | real test days, all cameras: 09-18 0.681 -> 0.659, 09-19 0.606 -> 0.581; but 09-12 0.642 -> 0.673; pooled 0.596 -> 0.601 | no (fails pooled); strongest candidate if we accept test-day-only evidence |

| **week calibration** for hidden / hidden-future: the camera's bias on the other same-week day (truth / v10 blend on its cv2 hidden rows; the bank's folds hide B+G on 09-19 and D on 09-18, the real visible sets) applied as pred x k^a, const or +/-45/90-min window (`experiments/exp_week_calib.py`; cameras A C E F H, both test days) | hidden 0.4899 -> 0.4982 (best, const a=0.25), worse everywhere; hidden-future 0.5580 -> 0.5520 (+/-90, a=0.25) but 09-19 0.5399 -> 0.5400. Per-camera bias does not repeat within the week (E 1.017 / 0.902, A 1.018 / 1.091) | no |
| **noise-aware missing gate**: weights per camera group x the camera's released minute noise that day (median abs deviation from the 9-min median / level; <5% calm, 5-10% mid, >10% jumpy), linear interpolation as an extra expert (`experiments/exp_missing_noise.py`) | LODO: per-fold group gate 0.7618 -> 0.7543, better on 4/4 days; thresholds 0.06/0.12 also 4/4, all five threshold sets tried beat the baseline pooled. Calm: gbm .3 / TabPFN latest .5 / Chronos-ft .2; mid: gbm .4 / Chronos-ft .3 / interp .3; jumpy: Chronos-ft .6 / TabPFN v2 .2 / interp .2 | **yes (v19)** |
| **gate v3** for forecast / hidden-future / hidden: last value and 3 / 5 / 10-minute recent means as extra experts, horizon bins, LODO-fit scale per kind (`experiments/exp_gate_v3.py`) | every variant ties or loses on held-out days (forecast best 0.5281 = gate v2; scale factor fits to 1.00) -> the mixing layer is saturated | no |
| scale-up of hidden B / G / D (they are under-predicted on 5 of 6 day-cameras) | MAE-optimal scale per day jumps 0.91-1.13; LODO scale hidden 0.681 -> 0.697 | no |
| **cross-day Chronos-2 hidden expert** on top of v19's hidden mix (full-day fine-tune; B, G, D are the only real hidden cameras) (`experiments/exp_hidden_expert_v19.py`) | hidden B/G/D 0.681 -> 0.644 (w 0.4), better on 4/4 days at every w in 0.2-0.5; LODO-fit w 0.654 (3/4). About -0.009 on the total | **yes (v20)** |
| denoised targets (3-min median) | already tested 2026-11-01 (`experiments/exp_denoise.py`, `exp_smooth_tab.py`): kept for the forecast since v11, worse for the other kinds | (done) |
| prayer-response templates | already present as the plaza-profile features p_now / p_tgt / p_d (+ prayer-relative times) in forecast, hidden and hidden-future rows | (done) |

Note on same-week weighting: in the real test the other day of the same week DOES show the hidden cameras (B, G
are visible on Saturday, D on Friday), which the test-day folds cannot reproduce for B/G/D. That makes it more
promising for the real holes than the folds show, but it is not proven.

## Ideas not yet tried (ranked)

1. **I-M specific forecast gate refresh** with more I-M rows (they exist only on the two test days).
2. **Same-week weighting** if we accept test-day-only evidence (see above).

## Fine-tuned TiRex (2026-11-03, `scripts/tirex_ft.py`)

TiRex (NX-AI, 35M xLSTM) fine-tuned per test-day fold on the same series as fine-tuned Chronos (TSMixup included),
1000 steps, lr 3e-5, quantile loss, 512-minute contexts. Forecast validation (both test-day folds, 8177 rows):

| model | score (1.0 = last value) |
|---|---|
| TiRex untrained | 1.050 |
| TiRex fine-tuned | 0.962 (09-18 1.055, 09-19 0.840) |
| Chronos-2 fine-tuned | **0.601** |
| 50/50 TiRex-ft + Chronos-ft | 0.710 |

Not adopted. Training helped TiRex only a little. Likely reason (not tested here): Chronos-2 gets the prayer-time
features (time since / until the adhan) as inputs, so it knows a surge is coming; TiRex sees only past counts.
Notes: the library pads every input to 2048 minutes (18 s per training step), and a fully empty leading 32-minute patch
makes its gradients NaN; the script works around both.

## More fine-tuned Chronos-2 seeds (2026-11-03, `scripts/chronos_seeds.sh`, `scripts/chronos_seed_eval.py`)

Seeds 4-6 trained locally (5 min per fold); seed 7 failed (disk D: full). Forecast validation, mean of the first n seeds:
1: 0.621, 2: 0.623, 3: 0.616, **4: 0.601 (current)**, 5: 0.598, 6: 0.598, 7: 0.603 (seed 6 alone 0.711).
Median of 4 instead of mean: 0.605. The seed average has levelled off: about -0.003 at best, too small to trust on
this validation. Not adopted.

## Moirai-2 with prayer-time inputs (2026-11-03, `scripts/moirai_cov.py`, env .venv_fm)

Moirai-2 small (11M) given pr_since / pr_until / pr_near as known future inputs, zero-shot and fine-tuned per test-day
fold on the same series as fine-tuned Chronos (512-minute context, quantile loss). Forecast validation, 8177 rows:

| Moirai-2 | without prayer inputs | with prayer inputs |
|---|---|---|
| zero-shot | 1.015 | 0.966 |
| fine-tuned, 1000 steps, lr 5e-5 | 0.946 | **0.843** |
| fine-tuned, 3000 steps, lr 1e-4 | - | 0.841 |

Fine-tuned Chronos-2 (mean of 4 seeds) is 0.601; 25% Moirai + 75% Chronos 0.613; 50/50 0.667. The prayer inputs
help Moirai clearly (0.946 -> 0.843, both days), and longer training adds nothing. Not adopted: it does not reach
Chronos-2 and blending hurts. (Zero-shot Chronos-2 with the same inputs: 1.006.)

## Fixed blend weights for missing / hidden / hidden-future, leave-one-day-out (2026-11-04)

Gates (weights per camera group / noise bin) improved validation but cost on public (v16full 0.737 vs v10 0.728), so
only ONE fixed weight set per hole kind, fit on 3 days and scored on the 4th (0.1 grid over the model columns + linear
interpolation `ref`).

- **missing**: every fold picks gbm .4 / TabPFN-latest .4 / Chronos-2 gap filler (chronos_ms_ft) .2. Held-out
  vs v10: 09-11 0.946 -> 0.918, 09-12 0.895 -> 0.870, 09-18 0.740 -> 0.723, 09-19 0.709 -> 0.683 (4/4).
  Interpolation as an extra expert hurts. Built as **v27ms** (v22fm + these missing weights; only missing rows change).
- **hidden**: the current TabPFN v2 .5 / latest .5 is what 2 of 4 folds pick; refits do not beat it on held-out days.
- **hidden-future**: the current gbm / v2 / latest thirds beat every refit on held-out days.
  -> the mixing weights for hidden and hidden-future are already at their best; gains there need better models.

Real missing gaps (53 gaps, 464 rows, 1-19 minutes, median 9) match the simulated ones (5-20, median 10) in length,
camera and time of day, so the simulation is not why validation and public disagree.

## Test-week flag for the hidden-camera TabPFN; TabICL (2026-11-04)

`experiments/exp_sameweek_tabpfn.py` (test-day folds, each camera hidden in turn, TabPFN v2, cameras A-H as inputs):

| variant | all cases | cameras whose other test day is visible | 09-18 | 09-19 |
|---|---|---|---|---|
| base | 0.552 | 0.530 | 0.485 | 0.650 |
| other test day x3 in context | 0.632 | 0.618 | 0.570 | 0.722 |
| **"same week" flag column** | **0.491** | **0.463** | 0.467 | 0.526 |
| TabICLv2 (tabicl 2.2.0) | 0.610 | 0.581 | 0.606 | 0.615 |
| TabPFN + TabICL mean | 0.563 | 0.537 | 0.532 | 0.607 |

The flag helped in 7 of 10 usable cases. In production (`scripts/hidden_week_flag.py`, v29wk = v27ms with flagged hidden
TabPFN), the real B/G/D predictions moved only 1.4-2.8%. Likely reason: production also feeds cameras I-M, which are
released only on the two test days, so their presence already marks test-week rows (the hidden_use_IM gain,
0.533 -> 0.501). The flag mostly duplicates that. TabICL rejected (worse than TabPFN; blend worse too).
