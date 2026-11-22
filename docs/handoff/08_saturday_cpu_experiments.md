# Saturday CPU experiments and production comparison

Recorded November 20, 2026. Two candidates passed CPU screening. The cached production forecast comparison failed the adoption threshold. The Camera D live-phase candidate also failed on the refitted production recipe. The missing-gap donor and forecast-disagreement candidates also failed on the cached production recipes.

## Competition context

Friday, September 18 is the public leaderboard. Saturday, September 19 decides the private ranking. Each hole type contributes one quarter of the score. Within a hole type, the score is the sum of absolute prediction errors divided by the sum for the host reference. Lower is better. A reduction of 0.01 in an entire hole type reduces the overall score by 0.0025. A reduction measured on a subset or against a simpler baseline does not establish an overall score change.

The repository records 0.621 for `v67s10final`. A leaderboard best of 61.21 was reported in the conversation and was not verified against live Kaggle. The current primary pick is `v67s10final`. The current hedge is `v71hedge`, with `v68hedge` as fallback per the [final submission runbook](../../final_sub/README.md). Comparing the primary and hedge CSVs found 1,957 changed values, all on September 19. This experiment work did not submit or select a file on Kaggle.

## Measured results

| Experiment | Evaluation | Baseline | Candidate | Delta |
|---|---|---:|---:|---:|
| Forecast prayer-transition correction | Last observed count, A–F, equal source-day weight | 1.0000 | 0.9942 | −0.0058 |
| Missing gap with overlapping-camera shape | Interpolation, pooled held-out hours on Sep 19 released data | 1.0000 | 0.7703 | −0.2297 |
| Camera D hidden-future with live prayer phase | Single CPU GBM, pooled B/C/F masks | 0.5748 | 0.5508 | −0.0240 |

Negative deltas favor the candidate. Pooled scores sum errors and reference errors over the measured cohort before dividing. Mask and source-day means give different weights. The screens used a 0.01 improvement threshold with consistency across evaluation cells. Neither successful screen has been measured against production.

### 1. Forecast prayer-transition correction

The correction estimates a constant shift for each camera and forecast origin. It uses the last ten released minutes through the cutoff, comparing two five-minute windows. Features include the camera and plaza median trends, minutes relative to the nearest prayer, and their interactions. It fits a regularized smooth absolute-error objective to each window's median residual. The correction applies within 30 minutes of prayer and is capped at 25% of the host-reference level, with a floor of 10 people on the scale used for normalization. A synthetic check confirmed that changes to counts after the cutoff leave these inputs unchanged.

The real-data CPU run used persistence as the baseline across 5,295 forecast rows. It held out entire source days, keeping alternate masks of the same day together. Friday September 11 improved from 1.0000 to 0.9688, while Saturday September 12 worsened to 1.0196. This screen failed the 0.01 threshold and the Saturday consistency check. The production run uses eight masks and requires a mean improvement greater than 0.01, a majority of source days improved, and an improvement on the September 19 released-data proxy.

The cached production run improved from 0.6329 to 0.6301 across four equally weighted source days (−0.0028), with the September 19 released-data proxy worsening from 0.6313 to 0.6318. It failed the adoption threshold. [Production forecast results](../../logs/prayer_transition.csv)

The production forecast recipe is 0.10 GBM, 0.125 fine-tuned Chronos-2, 0.375 zero-shot forecaster mean, and 0.40 TabPFN v2. The script also reports a hindsight diagnostic using the true median residual per window. That score shows how much error a perfect level adjustment could remove and is excluded from candidate predictions. The cached production members can have overlapping training sets across outer folds. A fully isolated estimate requires regenerating base predictions inside each outer fold.

[Experiment script](../../experiments/exp_prayer_transition.py) · [Persistence results](../../logs/prayer_transition_persistence_proxy.csv)

### 2. Missing gaps with overlapping-camera shape

Simulate 5–20 minute gaps in September 19's released counts, using the lengths observed for each camera in the actual missing-gap layout. Candidate start times are five minutes apart. Require all target counts and both endpoints to be available for scoring, and keep the bracket within a single clock hour. Within an hour, simulated gap windows can overlap. The 3,439 scored window rows therefore include repeated minutes. The 11 held-out hours all come from one day.

The baseline is straight-line interpolation between the two observed endpoints. When a predefined overlapping camera has observations across the same bracket, subtract its own endpoint interpolation and use the resulting shape as an additive correction. Fit a separate nonnegative ridge-shrunk scale per target camera on the other hours, with the coefficient capped at 2. Fall back to interpolation when the donor is unavailable. The correction is zero at the endpoints by construction. This uses observations after the gap as permitted for missing rows.

The pooled score improved by 0.2297 and all 11 held-out hours improved. This is evidence that the donor can beat interpolation on these masks. Production already uses partner information in the GBM, and it also uses TabPFN and Chronos. The incremental benefit against that blend is unknown. See the [G33 partner experiment](../../experiments/exp_missing_partner.py) and [G58 interpolation comparison](../../experiments/exp_missing_transition.py).

**Production comparison.** First use the bank's existing missing-gap cohort and recover the matching blanked tables and gap endpoints. If the bank does not preserve those masks, regenerate baseline member predictions on the exact Saturday simulation masks used by the candidate. Compare the production 0.40 GBM, 0.40 TabPFN, and 0.20 Chronos gap-filler blend against a fixed donor-based adjustment fitted to *production residuals* on training hours. Score all matched rows, including the fallback rows, and report donor coverage, hourly results, and the pooled ratio. Test the six-generation TabPFN hedge separately if those predictions are available.

[Per-hour results](../../logs/saturday_missing_donor_cpu.csv)

### 3. Camera D hidden-future with live prayer phase

Train the same CPU histogram GBM twice, with and without five features describing the observed movement of visible cameras. The features are the median older and recent log-count changes and the fractions of cameras rebounding, falling, or rising. They use the 20-minute history ending at the cutoff and apply from 20 minutes before prayer to 35 minutes after prayer. Camera D contributes no inference input. The baseline uses the repository's existing hidden-future features, including scheduled prayer times. Both models use 150 boosting iterations, at most 15 leaves, L2 regularization of 2, and a weighted absolute-error objective on log counts.

Fit on other source days, recomputing the plaza profile inside each fold. The evaluation covers 490 rows across B, C, and F. B and F share September 12, while C uses September 11. Improvement holds for both source days. The mean delta with each source day weighted equally is −0.0235.

| Mask | Source day | Baseline | Live phase | Delta |
|---|---|---:|---:|---:|
| B | September 12 | 0.4086 | 0.3930 | −0.0156 |
| C | September 11 | 0.6649 | 0.6426 | −0.0223 |
| F | September 12 | 0.6435 | 0.6098 | −0.0336 |

**Production comparison.** Recreate the [G61](../paper/data/saturday_tests.csv) 10-LightGBM plus 3-CatBoost ensemble on the same labelled Camera D rows. Use identical masks, seed lists, target transforms, weighting, and cutoffs for both arms. Add only the live-phase features to the candidate. Include the established Friday 18 Camera D proxy if its predictions and inputs can be reconstructed. The bank can identify labelled rows and references, but its generic GBM column should not be assumed to contain G61. Verify the baseline against the G61 recipe and rebuild it if needed. Report pooled, per-mask, and equal-source-day results. Require a reduction greater than 0.01 on the matching hidden-future comparisons and improvement on most Saturday-style masks before proposing a change to the finals.

**G61 direct-ensemble follow-up.** On 772 rows across the original Fri18, B, C, and F cohorts, the refitted 10-LightGBM plus 3-CatBoost baseline reproduced all four logged G61 L10C3 scores. The five features improved two of four masks and reduced the mean ratio by 0.0008. The original G61 rehearsal scores the direct component. The submitted model also blends in a 30% forecast-mapped component and weights the direct fit by the square root of one plus the count.

**Production-recipe follow-up.** Refit the weighted direct 10-LightGBM plus 3-CatBoost component and held the 30% forecast-mapped component fixed across both arms. The matched mean ratio moved from 0.55455 to 0.55408 (−0.00047), with two of four masks improving. The mean gain on B/C/F was 0.00062 and only B improved. Equal source-day weighting gave a delta of −0.00007. The candidate failed the 0.01 threshold and the mask consistency check, so there is no basis to change the hedge. [Refitted 70/30 scores](../../logs/g61_live_phase_blend.csv)

[Paired G61 script](../../experiments/exp_g61_live_phase.py) · [Direct-ensemble scores](../../logs/g61_live_phase.csv)

[Experiment script for both CPU screens](../../experiments/exp_saturday_cpu.py) · [Per-mask results](../../logs/saturday_hidden_future_live_phase_cpu.csv)

## Inputs, reproduction, and handoff

- Kaggle provided `data/raw/{train,test,recordings,sample_submission}.csv`. The workspace had the raw inputs and regenerated A–F masks when these results were measured. A fresh checkout needs the Kaggle files again. Keep competition data and credentials out of Git.
- The missing cache is **`data/cache/bank_v2.pkl`** from the original experiment checkout. It contains labels, baseline references and many model prediction columns. Transfer it privately under that exact path. Use only a pickle from the trusted original workspace because loading pickle can execute code. [Bank builder](../../scripts/bank_v2.py)
- The validation bank is available in the private Hugging Face weights repository under `data/cache/bank_v2.pkl`. The download from [commit 4a4dc73](https://huggingface.co/FatimahEmadEldin/mda-crowdcount-weights/commit/4a4dc73ac6c1134df0ff3afa9b4723b31b3f5d50) was verified at 11,039,992 bytes and read using pandas 3 and PyArrow.
- Keep prediction comparisons paired on identical rows. Drop unlabelled or unscorable rows before scoring, report coverage, and do not drop difficult rows from only one arm. Keep masks from the same source day together when fitting or summarizing a held-out-day result.

From the repository root, with NumPy, pandas, SciPy, and scikit-learn installed:

```bash
python scripts/make_replica.py --tags A B C D E F
python experiments/exp_saturday_cpu.py
# After restoring the trusted validation bank:
python experiments/exp_prayer_transition.py
# Requires LightGBM and CatBoost:
python experiments/exp_g61_live_phase.py --blend
```

## Cached production follow-up

The donor residual test regenerated the original simulated gaps on September 18 and 19 using the documented seeds. Each scored row matched the stored gap geometry, target count, and reference. The A–F comparison used the original released replica masks and matched their scored targets to the bank. Both arms used the same rows, including rows with no usable donor. The correction was fitted outside the held-out clock hour and capped at 15% of the production prediction.

| Candidate | Equal-source-day mean delta | Sep 19 proxy delta | Masks improved |
|---|---:|---:|---:|
| Production missing-gap blend plus donor residual | +0.00416 | +0.01225 | 3 of 8 |
| Forecast shrinkage toward persistence on disagreement | +0.03335 | +0.03576 | 0 of 8 |

For forecast disagreement, the fixed rule moved 15% toward the last observed count when the range across the four blend slots exceeded 30% of their median (with a 10-person floor on that median). No thresholds were retuned after scoring. The donor result did not justify a follow-up with time-varying donor coefficients. Both experiments support keeping the existing primary and hedge.

[Experiment code](../../experiments/exp_cached_saturday.py) · [Missing-gap scores](../../logs/missing_donor_production.csv) · [Forecast scores](../../logs/forecast_disagreement_shrink.csv)
