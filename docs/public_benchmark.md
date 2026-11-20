# Internal benchmark: what the leaderboard has told us, and how much to trust it

Built 2026-11-04. Scores are lower = better. "Per-kind" = the score of one hole type (forecast, hidden, hidden-future,
missing). The leaderboard score is the plain average of the four.

## 1. Exact public scores per hole type, from our own submissions

25 pairs of our submitted files differ in **only one** hole type. For such a pair, 4 × (difference of public scores)
is exactly the public difference for that hole type, up to ±0.002 from the leaderboard's rounding.
Script: `scripts/public_kind_table.py`, output in `logs/public_kind_table.csv`.

| hole type | version | public, vs v27ms |
|---|---|---|
| forecast | v22fm = v27ms (4 forecasting models averaged, weight 0.5) | 0.000 |
| forecast | v28_23d (same, weight 0.35) | 0.000 |
| forecast | v26 (+ TiRex, Toto, multivariate Chronos) | +0.004 |
| forecast | v10 (fine-tuned Chronos only) | +0.020 |
| forecast | v23a (7 zero-shot models) | +0.028 |
| forecast | v21zs (zero-shot Chronos only) | +0.044 |
| forecast | v23c (forecasting models weight 0.65) | +0.048 |
| forecast | v21fg (forecast gate) | +0.104 |
| hidden | v21hx (cross-day Chronos hidden expert) | +0.052 |
| missing | v10-v26 weights (gbm .6 / TabPFN .2 / .2) | +0.020 |
| hidden-future | (never varied: v30cf would be the first point) | – |

## 2. How few independent pieces the leaderboard rests on

Errors inside one hole group move together (mostly a level error). So what counts is the number of groups, not rows:

| hole type | groups in the real test | offline groups (test-day folds) |
|---|---|---|
| forecast | 180 windows (day, now, camera) | 996 |
| hidden-future | **33** windows | 415 |
| hidden | **3** camera-days (B, G on Friday, D on Saturday) | 21 |
| missing | 49 gaps | 177 |

The hidden score on the leaderboard is effectively three numbers, and hidden-future rests on 33 windows. Any public
verdict on those two hole types is mostly luck.

## 3. The benchmark (`scripts/benchmark.py`)

For a candidate vs a baseline, per hole type: the offline difference, its offline uncertainty, the chance it is truly
better, and how much the leaderboard could move by chance for that size of test.

| comparison | offline difference (± SE) | chance it is better | leaderboard chance spread (full test / 50% public) | what the leaderboard said |
|---|---|---|---|---|
| missing: v27ms vs v22fm | −0.021 ± 0.014 | 92% | ±0.026 / ±0.037 | −0.020 ✅ agrees |
| forecast: v22fm vs v10 | +0.098 ± 0.017 | 0% | ±0.040 / ±0.057 | −0.020 ❌ disagrees by 2–2.5 spreads |
| **hidden-future: v30cf vs v27ms** | **−0.036 ± 0.012** | **99.9%** | ±0.042 / ±0.059 | not submitted |

## 4. What this means

1. **v30cf is very likely a real improvement** (99.9% offline). The leaderboard may still not show it: with only 33
   hidden-future windows, a true −0.036 can appear anywhere from about −0.15 to +0.08.
2. **The forecast disagreement (fine-tuned Chronos vs the average) is the one real puzzle.** Offline is confident one
   way, the public score points the other, and 2–2.5 spreads is borderline for chance.
3. **Which one to trust depends on how Kaggle splits public and private.** This is not documented.
   - If the split is by **random rows**, public and private share the same 180 windows, so the public verdict carries
     over to the private board and should win for the final choice.
   - If the split is by **day** (public = one test day), the private board is the other day, and offline (both days,
     5× more windows) is the better guide.

   One submission can tell them apart: v27ms with only Saturday's holes replaced by the host reference. If the public
   score does not move, public = Friday only.
