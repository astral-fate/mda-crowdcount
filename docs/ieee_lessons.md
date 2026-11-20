# What TrafficFlowBench teaches us

Written 2026-11-07 03:20. Source: `research/IEEE-TrafficFlowBench` (37 public notebooks, the organiser repo,
one participant's experiment notes), read by two reviewers, plus four checks run on our data tonight.
All author numbers are quoted from their notebooks; "we checked" lines are our own runs.

## Why it is a good analogue

TrafficFlowBench Task 1 fills masked sensor cells (our **missing** and **hidden**), and Task 2 forecasts six steps
from one hour of history with persistence as baseline (our **forecast**). Its winners report the same pain we
have: local validation ranked model families wrongly against the leaderboard.

## Their main lessons, and what our data says

| Their lesson | Their evidence | Our check tonight | Verdict for us |
|---|---|---|---|
| Scored forecast origins are **selected** by what happens after them (onsets at exactly T+30 in 39 of 40 windows) | training on matched windows: leaderboard 0.79481 to 0.84061 | real origins are followed by a rise 45% (Fri) / 56% (Sat) of the time and are flat only 17-21%; our bank is 46% flat | **real difference**, but reweighting the bank to the real mix does not flip our recipe ranking (v22fm 0.61, TabPFN-heavy 0.50) |
| **Statistics fitted on the target day** inflate local scores | leave-one-day-out profiles: local down, leaderboard +0.004 / +0.008 | replica copies exclude their source day; test-day Chronos predictions are stored per fold | not proven either way; needs the perturbation test below |
| **Released files hold rows after the cutoff** that must not be used | 32 of 32 samples | our released test days contain rows after every forecast `now` | must be proven unused by a perturbation test |
| Minute noise is **white in time but shared across sensors**, so a neighbour's single-minute surprise predicts the target's | lag-1 residual autocorrelation about -0.5; state score 0.9089 to 0.9141, leaderboard +0.0028 | our lag-1 = **-0.58** (same); shared noise only for camera pairs with overlapping views: **A-E 0.72**, E-F 0.41, **B-G 0.39**, A-F 0.32, all others near 0 | **transfers, for those pairs only** |
| **Observed-or-imputed flags** for neighbour sensors next to raw and filled values | 0.934905 to 0.941802 local, leaderboard +0.004 (bundled with an ensemble change) | not yet tested | worth one test for missing and hidden |
| Score **one-sided gaps** (touching the day's start or end) separately | a method ranking flipped once day-edge cells were excluded | not yet tested | cheap diagnostic for missing |
| **Measure the ceiling per slice** before building | 99.95% of their error sat in one slice; three bias stacks gained 0.004-0.22% | partly done earlier (error budget) | keep as a gate before new models |
| Physics, U-Net, low-rank, CNN second opinions | mostly worse than trees or not robust | our deep imputers and low-rank already failed | **do not transfer** |

## What this changes

1. **The forecast reversal has one candidate cause left: what the trained models see.** We have now ruled out
   origin age, density, prayer phase, level, trend, the 11-origin sample size and the rise/flat/fall selection.
   Their audit method is the decisive test: blank every row after each validation origin, on all cameras and in
   every fitted component, rerun, and require identical predictions. If predictions change, the bank was flattering
   TabPFN and fine-tuned Chronos, and our forecast weights should move toward v22fm-style averaging on Saturday too.
2. **A new feature for the missing kind:** the partner camera's single-minute surprise (its value minus the mean of
   its two neighbouring minutes), only for pairs with shared noise (A-E, E-F, B-G, A-F). Missing is at 0.696 against
   a floor near 0.58, so the realistic gain is small.
3. **Observed-or-imputed flags** for donor cameras in hidden and missing rows, for test days where a donor has its own gaps.

## Ranked next experiments

| # | Experiment | Kind | Cost | Why |
|---|---|---|---|---|
| 1 | Perturbation invariance of the forecast pipeline on one replica copy | forecast | ~2 GPU-h | only remaining explanation of the reversal; decides forecast weights for the final |
| 2 | Partner-surprise feature for A, E, F, B, G missing holes | missing | ~1 h CPU | measured shared noise; same mechanism gave them +0.0028 |
| 3 | Observed-or-imputed donor flags | missing, hidden | ~1 h | +0.004 for them, bundled |
| 4 | One-sided vs two-sided gap split | missing | 15 min | diagnostic only |
