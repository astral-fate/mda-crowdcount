# Root causes of the remaining error, and the gated expert (2026-11-02)

## Why validation and leaderboard disagreed

| check | what it gets right | what it misses |
|---|---|---|
| old `cv2` folds | the test days themselves (cameras I-M, test-week crowd) | real hole layout: 30-min blanks after each `now`, real now positions, short real gaps |
| replica (`scripts/make_replica.py`) | the exact real hole layout | cameras I-M (absent on train days), the test-week crowd |

v11 scored 0.723-0.735 on the replica (public 0.730) while cv2 said 0.62. v12 was picked on the replica alone
(0.735 -> 0.682) and scored 0.745 public: dropping Chronos looked right on the replica, but Chronos is the best
forecaster on cameras I-M and on medium/quiet cameras of the test days. **Rule since then: a change ships only
if it wins on both checks.** Both are pooled into one validation bank (`scripts/bank.py`, ~15k held-out rows,
4 days: 09-11, 09-12 replicas; 09-18, 09-19 test-day folds) and every choice below is scored leave-one-day-out.

## Error analysis (`scripts/error_analysis.py` -> `docs/error_analysis.md`)

**Forecast: no model is best everywhere.**

| slice (share of reference error) | TabPFN v2 | Chronos | GBM |
|---|---|---|---|
| busy cameras, top level quartile (58%) | **0.445** | 0.582 | 0.528 |
| medium-level cameras (37%) | 0.76-0.80 | **0.63-0.66** | 0.78-0.80 |
| 15-45 min after a prayer, crowd leaving (28%) | 0.628 | **0.482** | 0.695 |
| cameras I-M (10%) | 0.746 | **0.671** | 0.741 |

One fixed blend weight per kind therefore under-uses both models: TabPFN is the specialist for busy cameras,
Chronos for medium/quiet cameras, cameras I-M and post-prayer dynamics.

**Hidden-future:** systematic under-prediction (median log error about -0.05) with day-level offsets up to
+/-0.15: most of the error is the hidden camera's day-level scale, not its shape.

**Hidden:** all models fail 15-45 min after prayers (ratios 0.87-1.6), when each camera's share of the plaza
changes fastest. The newest TabPFN is the strongest base model on the cameras actually hidden (B, G, D).

**Missing:** the v13 blend (GBM + both TabPFNs + Chronos two-way gap fill 0.2) beats v10 on all four days
(0.777 vs 0.789); on cameras I-M the gap fill alone is far better (0.854 vs ~0.99).

## The gated expert (`scripts/expert.py`, `models/expert/forecast_gate.json`, `pipeline.apply_forecast_gate`)

Blend weights per **camera group x level of the last released value** (both known at test time), fitted on the
bank. Leave-one-day-out (each day predicted by weights that never saw it):

| forecast | 09-11 | 09-12 | 09-18 | 09-19 | pooled |
|---|---|---|---|---|---|
| v10 fixed blend | 0.563 | 0.571 | 0.568 | 0.530 | 0.554 |
| best fixed blend (refit) | 0.542 | 0.554 | 0.590 | 0.530 | 0.562 |
| **gated expert (6 gates)** | **0.509** | **0.553** | **0.559** | **0.509** | **0.535** |
| free LightGBM stacker | 0.521 | 0.593 | 0.632 | 0.515 | 0.576 (overfits 4 days) |

Gate weights: busy A-H cameras TabPFN 0.9 + Chronos 0.1; medium A-H Chronos 0.8; quiet A-H Chronos 0.6 + GBM 0.4;
I-M quiet/medium Chronos 0.7-0.8. Finer gates (horizon, prayer phase, other level cut points) score 0.531-0.540:
the gain is not a tuned threshold. For hidden, hidden-future and missing, gating did not beat the v13 weights.

## v14 = gated forecast + v13 (leave-one-day-out, per kind)

| kind | v10 | v14 |
|---|---|---|
| forecast | 0.554 | 0.535 |
| hidden (B/G/D) | 0.681 | 0.655 |
| hidden-future (B/G/D) | 0.603 | 0.562 |
| missing | 0.789 | 0.777 |
| mean | 0.657 | 0.632 |

On the two test-day folds alone the mean improves by about 0.020, which would move the public 0.728 to roughly
0.71 if it transfers.

## Open root causes (next)

1. Hidden-future day-level scale bias: estimate the hidden camera's day scale from its relation to the plaza
   on the other days of the same weekday.
2. Post-prayer surges for hidden cameras: features for the phase of the surge (minutes since the prayer's
   iqama, Jumu'ah flag) inside the hidden models.
3. A Chronos-specific level gate inside the TabPFN forecaster (context sampled by level band).

## Round 2 (same day): what else was tried, leave-one-day-out on the bank

| idea | result | kept |
|---|---|---|
| online per-day expert weights (backtest each model on the same day's earlier released minutes) | forecast 0.537 -> 0.544-0.566 (worse at every setting) | no |
| day-level scale correction (hidden, hidden-future, missing, forecast) | worse or flat: day offsets change sign | no |
| smoothed gap edges (2-5 released minutes per side) for missing | 1.01-1.11 vs 1.00 for the single-minute line | no |
| level / camera / gap-length gates for hidden, hidden-future, missing | at best ties v13 weights | no |
| **test-shaped 5-bag TabPFN forecaster** | test-day: alone 0.5787 -> 0.5788, in blend 0.5487 -> 0.5466, I-M 0.682 -> 0.672; replica 0.509 -> 0.489 | **yes** |
| **forecast gate v2** (TabPFN expert = test-shaped TabPFN) | 0.551 (v10) -> 0.533 (gate v1) -> **0.528**, better than v10 on all 4 days | **yes -> v15** |

v15 (configs/v15.yaml) = gate v2 forecast + v13 hidden / hidden-future / missing. Leave-one-day-out vs v10:
forecast 0.551 -> 0.528, hidden 0.681 -> 0.655, hidden-future 0.603 -> 0.562, missing 0.789 -> 0.777
(mean -0.026; on the two test-day folds alone about -0.021, i.e. public 0.728 -> ~0.707 if it transfers).

## Round 3: better base models where blending had hit its limit

| idea | leave-one-day-out result | kept |
|---|---|---|
| **fine-tuned two-way Chronos-2 gap filler** (`scripts/chronos_imputer.py`, `modal_app/chronos_impute_ft.py`): one model per held-out day, trained on every other day; each camera with its 5 most correlated neighbours (o1..o5) + prayer features as known-future covariates, plus time-reversed copies so one model fills forward and backward | alone 0.972 (zero-shot 0.913) but **cameras I-M 0.778** (zero-shot 0.854, GBM 0.995); fixed blend 0.777 -> 0.766 | **yes** |
| **missing gate by camera group** with it (A-H: GBM .4 + TabPFN latest .4 + imputer .2; I-M: imputer 1.0) | **0.777 -> 0.762**; test days 0.737 -> 0.715 and 0.702 -> 0.681 | **yes** |
| TabPFN seed ensemble (random_state 0/1/2) for hidden | 0.6549 -> 0.6524 (3 of 4 days better); n_estimators 32 similar | **yes** (`tabpfn.hidden_seeds`) |

**v16** (configs/v16.yaml) = v15 + missing gate + 3-seed hidden TabPFN. Leave-one-day-out vs v10: forecast 0.551 -> 0.528,
hidden 0.681 -> 0.652, hidden-future 0.603 -> 0.562, missing 0.789 -> 0.762 (mean 0.657 -> 0.626). On the two test-day
folds alone: about -0.027, i.e. public 0.728 -> ~0.70 if it transfers.

## Round 4 (wide search; leave-one-day-out, bar = better pooled AND on >= 3 of 4 days)

| idea | result | kept |
|---|---|---|
| same-day in-context rows for the TabPFN forecaster (`experiments/exp_sameday_fc.py`; rows with target <= now only) | gate 0.5281 -> 0.5289 best (2/4 days); helps after 16:00 and on Saturdays, hurts mornings/Fridays | no |
| Chronos 600-min inference context (`scripts/chronos_longctx.py`, same checkpoints) | gate 0.5281 -> 0.5257 but 2/4 days | no |
| cross-day Chronos-2 covariate regression for hidden (`experiments/exp_chronos_hidden.py`): zero-shot 0.78; fine-tuned windowed 3 seeds fails (cam_B 0919) | no |
| same, fine-tuned full-day (run hidf1, 1 seed) blended 0.4 with v16's hidden | 0.6549 -> 0.6409, 3/4 days (0919 0.583 -> 0.598); single seed, picked among variants | optional **v17** |
| v16 as one reproducible run (`configs/v16full.yaml`) | matches the assembled v16 within 0.01-0.4% | yes |

Modal workspace was disabled during round 4 (`ConflictError: workspace ... is disabled`), so no more GPU seeds.

## Why v12 and v16 lost on the public board (found 2026-11-02 after v16full = 0.737)

Hidden and hidden-future weights (v13: TabPFN latest-heavy for hidden, masked GBM .9 for hidden-future) were chosen
on cameras B/G/D only (~1.3k rows; on the test-day folds these cameras are hidden on the OPPOSITE weekday from the
real test) and on the replica. On ALL cameras of the two real test days (3.6k-4.1k rows) the v10 weights are better:

| test-day folds, all cameras | v10 weights | v13 weights |
|---|---|---|
| hidden 0918 / 0919 | **0.453 / 0.573** | 0.473 / 0.605 |
| hidden-future 0918 / 0919 | **0.565 / 0.542** | 0.641 / 0.587 |

Decomposition on the test days: forecast + missing gates about -0.011, hidden + hidden-future reweighting about
+0.020 -> net +0.009 = exactly the public change v10 0.728 -> v16full 0.737. **Rule: the primary proxy is ALL cameras
on the two real test days; the replica and camera subsets are secondary.**

v18 (configs/v18.yaml) = v16full models + forecast gate v2 + missing gate, hidden and hidden-future back on v10
weights (3-seed hidden TabPFN, masked hidden-future GBM). Expected public about 0.717 (v10 0.728 - 0.011).
