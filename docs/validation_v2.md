# Validation v2: can a bigger check predict the leaderboard?

Built 2026-11-04 from `docs/superpowers/specs/2026-11-04-validation-bank-v2-design.md`. Scores are lower = better.

## The short answer

**No. The bigger check does no better than the old one, so it fails the rule we set before building it.**

On the same 8 submissions, every check (the 2 test days alone, the old 4 days, the new 8 copies) gets the same 4 of
the 5 big leaderboard changes right, with the same rank correlation (0.73). Adding the 4 short recordings makes it
worse (0.68).

The one change they all get wrong, they get wrong the same way:

> Offline, every check says **adding the average of the forecasting models (v10 → v22fm) makes things worse**
> (+0.014 to +0.025). On the leaderboard it made things **better** (−0.005).

*Correction: a first version of this report said the new check ranked far better (0.73 vs 0.21). That was wrong.
The old check had been scored with one extra submission (v21hx), and that submission alone dragged its score down.
An independent review caught it. All checks are now scored on the same 8 submissions.*

![validation v2](eda/validation_v2.png)

*How to read it: each dot is one submission. If a check agreed with the leaderboard perfectly, the dots would climb from
bottom-left to top-right. In every panel v10 sits far too low: the check thinks it is the best, the leaderboard
disagrees.*

## What was built

The data only has 2 full training days, so the extra "days" are **masked copies** of those days, each cut like a test day:

| copies | made from | cut like | hidden camera(s) |
|---|---|---|---|
| A, C, E | Fri 11-09 | Fri test layout, Sat layout, Fri layout with forecasts 15 min later | B+G, D, B+G |
| B, D, F | Sat 12-09 | Sat test layout, Fri layout, Sat layout 15 min later | D, B+G, D |
| S1–S4 | the 4 short recordings (2–3½ h) | test-like holes | one camera each |
| 2 test days | the real test days | each camera hidden / gapped in turn | all |

Every model ran on every copy with that copy's own day **kept out of training**. The review found no leaks. The models
were GBM, TabPFN v2 + latest, fine-tuned Chronos (4 seeds), the Chronos gap filler, and 8 zero-shot forecasters.
Copies of the same day are averaged before scoring.

## Results (same 8 submissions in every check)

| check | days used | big changes right | rank correlation with public |
|---|---|---|---|
| test days only | 2 | 4 / 5 | 0.73 |
| old: 4 days (A, B + test days) | 4 | 4 / 5 | 0.73 |
| new, without the short recordings | 8 copies | 4 / 5 | 0.73 |
| new, all copies | 12 copies | 4 / 5 | 0.68 |

The **short recordings add noise**. S2 and S4 score 0.94–1.14, worse than the host's simple baseline, because each
has only 135–150 forecast holes.

## How noisy is a single copy?

The same change scored on different copies of the **same day**:

| change | spread across copies of Fri 11-09 | Sat 12-09 | public |
|---|---|---|---|
| v22fm → v27ms (missing weights) | −0.018 to +0.008 | −0.014 to +0.002 | −0.005 |
| v27ms → v28_23d (lower forecaster weight) | −0.022 to −0.010 | −0.013 to −0.012 | 0.000 |
| v22fm → v23a (more forecasters) | +0.004 to +0.005 | +0.004 to +0.006 | +0.007 |

Caveat from the review: copies A and B use an older batch of fine-tuned Chronos files, and C–F use the new ones.
Fine-tuned Chronos alone scores 0.69 on A, 0.93 on C and 0.58 on E. So part of this spread is model-run difference,
not only where the holes fall, and the spread may be overstated. Even so, changes of about 0.005 are not readable from
one copy.

## What this means

1. **The validation set was not the bottleneck.** More copies did not help, and the test days alone rank as well as
   anything. Keep using the test-day folds as the offline check, and stop investing in validation design.
2. **No offline check can judge the forecasting-model slot.** All of them underrate the forecasting-model average
   relative to the leaderboard. Decide forecast-blend questions with public probes only.
3. Per the design's fail rule, the next big bet is **one multivariate Chronos-2** for all hole kinds.

## Files

- `data/cache/bank_v2.pkl`: every copy, every model column (28,733 rows). Built by `scripts/bank_v2.py`.
- `scripts/backtest_validation.py`: the recipes and the scoring. Outputs are in `logs/backtest_*.csv`.
- `scripts/replica_layouts.py`, `scripts/make_replica.py`, `scripts/replica_v2_models.py`, `scripts/replica_fm_tasks.py`,
  `scripts/bank_v2_queue.sh`: build the copies and run the models.
- Tests: `tests/` (48 pass).
