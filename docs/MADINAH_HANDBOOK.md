# Madinah Ethical AI Competition handbook

Evidence cutoff: 7 November 2026, Madinah time. Workspace: `D:\Madinah Ethical AI Competition`. This file consolidates the working setup, model recipes, experiment history and engineering handoff. The audit below takes precedence over claims quoted from older experiment notes.

## Start here

The task predicts missing minute-level people counts around Masjid Al-Ghamama in Madinah. The release contains anonymized camera labels and counts estimated from CCTV frames. There is no released video, person trajectory, drone or UAV component. The labels are averages of counter estimates from one frame every two seconds, so decimals are expected. The target is the released counting process, with its own measurement variation.

The last verified Kaggle snapshot placed our entry 18th at **0.715** with v36shr. First was **0.629**, second **0.682**. The gap to first was **0.086**. Friday is the public recording. Saturday decides final rank and hides camera D. The leader’s method and both teams’ private scores are unknown.

Use v36shr as the public baseline and v37sat as the Saturday hidden-future hedge. The existing CSVs are the authoritative prediction artifacts. The YAMLs do not capture every override. The previous audit verified 62 CSVs, 28,733 validation bank rows and 13 focused tests. None of the saved comparison recipes has missing predictions on labeled rows, although the scorer can reward missing predictions in a future run.

## Rules, data and evaluation

Competition: [Madinah Ethical AI Competition](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy). The local host snapshot dated 4 November records a submission deadline of 21 November at 23:59 Madinah time, five submissions per day, teams of up to four and two final selections. Check the live rules and timeline before any final submission. The competition feeds hackathon qualification and the organizer may request reproducible code.

| Recording | Date | Span, Madinah UTC+3 | Use |
|---|---|---|---|
| 20260904_1105 | Fri 4 Sep | 11:05–14:30 | Short training clip |
| 20260905_0426 | Sat 5 Sep | 04:26–08:00 | Short training clip |
| 20260905_1124 | Sat 5 Sep | 11:24–13:37 | Short training clip |
| 20260905_1900 | Sat 5 Sep | 19:00–21:44 | Short training clip |
| 20260911_1100 | Fri 11 Sep | 11:00–21:14 | Full training recording |
| 20260912_1100 | Sat 12 Sep | 11:00–21:14 | Full training recording |
| 20260918_1100 | Fri 18 Sep | 11:00–21:14 | Public test. B/G hidden |
| 20260919_1100 | Sat 19 Sep | 11:00–21:14 | Private test. D hidden |

`data/raw/train.csv` has 13,443 labeled rows on A–H, with counts 1.119–998.501. `test.csv` has 8,611 rows, 4,154 released observations and 4,457 prediction IDs across A–M. Released test counts range from 2.194 to 1146.893. I–M only appear on test days and have limited coverage. `recordings.csv` describes the time grid. `sample_submission.csv` supplies all 4,457 IDs and the reference predictions. The website's older row totals differ from the downloaded release. The exact scored-row eligibility behind that discrepancy remains unknown. Fill every released prediction ID.

| Kind | Fri IDs | Sat IDs | Prediction | Organizer reference | Information at inference |
|---|---:|---:|---|---|---|
| forecast | 1,230 | 1,430 | Visible camera at now + 1 through 15 minutes | Last available value within five minutes | Released observations through now |
| hidden | 564 | 285 | Camera hidden for the recording during a released minute | Scaled visible donor | Entire released table |
| hidden-future | 322 | 162 | Hidden camera at now + 1 through 15 | Scaled donor value at now | Released observations through now |
| missing | 218 | 246 | Short interior dropout | Linear interpolation | Entire released table |
| Total | 2,334 | 2,123 | | | |

Training may use released observations, including the other test day. For forecast and hidden-future, preserve the distinction between model training and per-query features. The host bars inference observations after the query’s cutoff, including later recordings of that day. Deterministic calendar features can describe the future minute without using future observations. For offline evaluation, exclude the held-out source from training and preprocessing. For same-day missing training, mask evaluation truth before creating simulated training gaps.

Each recording has 11 forecast origins. The release blanks all cameras for 30 minutes after each origin and evaluates horizons 1–15. Natural footage gaps, simulated dropouts and scheduled all-camera blanks have different causes. Keep them distinct in feature construction and evaluation. Index joins on recording, camera and minute, or on recording, camera, now and horizon for forecast caches. Submit unique `id,people` rows with finite nonnegative counts.

For each kind, divide the sum of absolute prediction errors by the sum of absolute errors of the reference on the same eligible rows. Average the four ratios equally. Lower is better, and the reference scores 1. A kind gain of .04 changes the overall score by .01. The overall gap to the snapshot leader requires .344 summed across the kinds. It cannot identify which kind accounts for the leader’s advantage.

Approximate Friday kind ratios for v27ms from the reference substitution probes are forecast .716, missing .696, hidden .820 and hidden-future .640. Friday reference shrinkage gives v36shr approximate ratios .716, .696, .812 and .636. The estimates inherit leaderboard rounding and the assumption that other kinds remain fixed. Saturday has no public measurement.

## Modeling system

`src/common.py` loads files and pivots recording tables to a complete minute grid. `src/train.py` creates training examples and model stores. `src/features.py` implements separate builders per kind. `src/pipeline.py` drives training, cached prediction mapping, ensembling and checks. `run.py` exposes stages. Training generally uses per-recording holdout, shared camera examples where appropriate and a separate target model for hidden cameras. Missing-data training additionally uses the same day's released rows.

| Component | Implementation and rationale | Limitation |
|---|---|---|
| Prayer features | `src/prayer.py` estimates local prayer times from date and coordinates. Encode since/until, signed nearest distance, prayer ID and Jumu’ah. Plaza-profile features describe expected crowd changes by minute. | Clock phase is a proxy. Actual arrival, peak and departure timing can shift. |
| Recent camera state | Latest count and age, recent means, trends, extrema, across-camera summaries and camera identity. | Short observations and synchronized blanks limit usable histories. |
| Forecast target | Model `log1p(y) - log1p(reference)` per minute, then invert with `expm1`. | Raw-count MAE favors accurate high-volume camera predictions. Log-scale loss can change tradeoffs. |
| GBM | Three LightGBM seeds 0–2 averaged, then mixed 50/50 with CatBoost. LightGBM L1 and CatBoost MAE. BIG forecast defaults include 63 leaves and 600 rounds. SMALL defaults include 7 leaves and 300 rounds. Hidden-future and missing use square-root level weighting in the v36shr config. | Regression on handcrafted context can miss fast transitions. More complex gates overfit the validation proxy. |
| Hidden features | Visible-camera levels, ranks, cross-camera summaries and ±5/10/20-minute lead/lag features. I–M augment the production TabPFN context. | Feature availability differs by recording. Symmetric windows are valid for hidden only. |
| TabPFN | In-context prediction on training rows, median inference in transformed target space. v2 and latest complement each other for hidden and hidden-future. Forecast v2 uses a 10k context recipe. | Context, model revision, seeds and installed backend must be recorded. Single-case fine-tuning was unstable. |
| Chronos-2 forecasting | Per-fold fine-tuning with TSMixup and prayer covariates. Four cached fine-tuned seeds. Primary cache metadata shows 2,000 steps, 360-minute context, batch 64, full fine-tuning and LR 1e-5. Zero-shot Chronos is a separate forecast member. | The cached fine-tuned and zero-shot recipes must be distinguished. Neither single-model validation nor more seeds reliably improves the leaderboard mix. |
| Other forecasting models | TimesFM-2.5 and Moirai-2 zero-shot contribute to the verified four-model slot. Bolt, Moirai large/MoE, TiRex, Toto and multivariate Chronos were compared. | Adding models indiscriminately worsened or tied the four-model mixture. |
| Hidden-future GBM | Uses visible history through now, prayer and direct prediction. Config also includes a forecast-based component. | Hidden target level is unobserved. Accuracy differs sharply by target camera. |
| Missing GBM and TabPFN | Start from interpolation and estimate corrections using endpoints, in-gap other cameras, same-day correlation and low-rank features. v36shr configuration includes 12 rounds of 300 simulated same-day gaps with multiplier 3 for the GBM. | Other-camera motion alone is a weak predictor of gap level. Synthetic gap results depend on sampling and masking. |
| Chronos imputer | Forward and reverse forecasts around the gap, using visible in-gap covariates. A fine-tuned version supplies the deployed missing mixture. | Runtime and context sensitivity. Univariate foundation gap fill and several deep imputers lost. |
| Other imputers | DFM/Kalman, low rank and PyPOTS SAITS, BRITS and ImputeFormer tested. | DFM and deep imputers failed transfer checks. Low-rank features were retained as one input. |
| Calibration and gating | Tested global, level, horizon, noise and camera-group gates, reference shrinkage, stackers and date calibration. | Forecast gates lost publicly. Small Friday hidden and hidden-future reference shrinkage transferred. |

### Authoritative baseline recipe

| Kind | v27ms base used by v36shr | v36shr override |
|---|---|---|
| Forecast | .10 GBM + .40 TabPFN v2 + .50 mean of four forecast members. Each contributes .125 total: fine-tuned Chronos-2, zero-shot Chronos-2, TimesFM-2.5 and Moirai-2. | None |
| Hidden | .50 TabPFN v2 + .50 TabPFN latest | Friday only: .70 base + .30 reference |
| Hidden-future | .334 GBM + .333 TabPFN v2 + .333 TabPFN latest | Friday only: .80 base + .20 reference |
| Missing | .40 GBM + .40 TabPFN latest + .20 fine-tuned two-way Chronos imputer | None |

v37sat retains v36shr except for the 162 Saturday D hidden-future predictions, which use GBM alone. v38gpool changes 280 Friday G hidden predictions, swapping in a pooled TabPFN context while preserving the .30 reference component. The mean absolute change is .578 people. v38gpool and the four single-family forecast probes were absent from the last verified submission history. The v35lk donor inversion scored .804. The mechanism gives fallback donor values at unreleased minutes, so both inversion variants are excluded from future selection.

## Validation and failure modes

| Validation path | Strength | Limitation |
|---|---|---|
| Old random row CV | Fast iteration | Time and recording dependence makes it optimistic |
| CV2 test-day proxy | Released observations come from the actual recording regime, with all available cameras | Forecast origins and target availability differ from the withheld windows. Its older train-day folds share a profile built before holdout |
| A/B replicas | Reproduce the shape of Friday/Saturday masks on full known recordings | Two source days from an earlier week and A–H only |
| Bank v2 | Cached comparison across 12 layouts and a common recipe set | Repeated masks share underlying truth. A/B and C–F Chronos provenance differs. Short clips add noise |
| Public paired comparisons | Direct Friday measurement on changed rows | One recording, limited precision, no Saturday information |

A/C/E derive from 11 September. B/D/F derive from 12 September. C/D switch layouts, E/F shift origins. S1–S4 use short clips. The bank also includes the two released test-day proxies. Group by source day for tuning and uncertainty. Group closely spaced forecast origins when estimating within-day variability. The archived bank comparison ranks four of five larger public deltas correctly and gives Spearman .73 for the main setups, .68 with short clips. All setups reverse the v10 to v22fm forecast preference. Increasing the mask count did not improve that disagreement.

The current backtest can score a missing prediction as zero numerator error while retaining its denominator. The replica scorer can silently compare different eligibility sets. Fix both by establishing eligible truth/reference rows independently of predictions, then require full candidate coverage. Check component coverage before blend renormalization. Treat approximated replica donor references and the exact test sample reference separately.

The centered nine-minute label median uses ground truth around a target and provides a smoothing diagnostic. It does not measure an irreducible noise floor. Oracle future change and oracle window-level corrections quantify where errors sit, but they do not predict achievable gains. Date-scale and shape diagnostics support further hypotheses, with no proof that the leader used any specific method.

## Operations and provenance

Root is `D:\Madinah Ethical AI Competition`. Active interpreter observed during this handoff is `C:\Python314\python.exe`, Python 3.14.4. Installed versions observed are NumPy 2.4.4, pandas 3.0.6, LightGBM 4.7.0, CatBoost 1.2.10, PyTorch 2.11.0+cu128, TabPFN 9.2.0, chronos-forecasting 2.3.2, Kaggle 2.2.5, PyYAML 6.0.3 and pytest 9.0.3. The `.venv_fm` and `.venv_toto` environments use Python 3.11.9. Installed versions are a snapshot and do not establish the exact versions used to train historical caches.

The local backend is default via `MDA_GPU=local` and `scripts/local_gpu.py`. Historical RTX 2060 6 GB tests put a 10k-row TabPFN case near 5.5 GB peak VRAM and roughly 75 seconds. Modal is an alternative backend and the earlier project exhausted its credits. The older volumes are `mda-hf-cache`, `mda-chronos-io` and `mda-deep-impute`. Local checkpoints are under `models/chronos_ckpt`. Check disk and VRAM before repeating large jobs. Use environment configuration for Kaggle and model access credentials. Do not include credential values in manifests or handoff archives.

| Path relative to workspace root | Role |
|---|---|
| `data/raw/` | Original released CSVs |
| `data/cache/` | Validation banks, fold/task payloads and cached model outputs |
| `data/preds/<run>/` | ID-indexed component predictions. A file named `chronos.csv` can be a composite forecast slot |
| `data/replica/<tag>/raw/` | Masked datasets and local truth |
| `models/<run>/` | Saved GBMs, metadata and sometimes output copies |
| `submissions/` | Built submissions and probes, including unsubmitted files |
| `configs/` | Run settings and submit messages. Inspect custom builders for overrides |
| `logs/` | Experiment output, score CSVs, intermediate arrays and job logs |
| `docs/audit_20261107/` | Hash inventory, score recipes, coverage and submission deltas |
| `experiments/` | Research spikes. Read module instructions and dependencies before running |
| `scripts/schedule_*.ps1`, `scripts/submit_*.ps1` | Historical Windows submission batches. Review each file and slot strategy before use |

Safe inspection commands from the workspace root:

```powershell
python scripts/audit_evidence.py
python run.py check --config configs/v36shr.yaml
python run.py check --config configs/v37sat.yaml
python -m pytest tests/test_score_replica.py tests/test_backtest.py tests/test_hidden_override.py tests/test_chronos_paths.py -q
```

The check stage writes a local check record. The backtest test regenerates its summary CSVs. For scratch replicas use `MDA_RAW`, `MDA_REP` and any necessary `MDA_HIDDEN` override. The runner blocks submissions in replica mode. Use a new run name when training. Preserve existing candidate hashes and predict into separate output paths. `run.py all` rebuilds generic stages and cannot reconstruct every custom candidate. Document parent CSV, raw-data hashes, prediction hashes, environments, exact builder, all changed slices, and expected output hash before replacing a file.

## Work queue and decision criteria

| Order | Action | Acceptance evidence |
|---|---|---|
| 0 | Fix both scoring coverage paths and add immutable candidate manifests | Explicit failure on missing eligible rows, fixed cohorts and byte-level or rounded-value reproduction |
| 1 | Diagnose real-origin versus proxy forecast conditions | Compare past blank duration, last-value age, camera coverage, level, trend, event phase and horizon. Quantify overlap and compare residuals on matched labeled windows without fitting to public labels |
| 2 | Finish same-weekday D hidden work | Match both TabPFN versions and seeds, evaluate the deployed ensemble. Report B and F as one Saturday source plus mask sensitivity. Document Friday controls |
| 3 | Test visible-camera event alignment for hidden targets | Infer phase from released visible camera rise/peak/decay patterns and add aligned donor features. Compare to fixed-clock donor and production in whole-source holdouts. Limit scope to hidden first |
| 4 | Test one forecast improvement tied to measured mismatch | Keep unaffected predictions identical. Require stable gains across source groups and valid cutoff behavior before considering a slot |

Same-weekday v2 x3 moved D hidden .7201→.6696 on B and .7157→.6911 on F. Friday controls moved .5698→.5905 on C and .5447→.5889 on Fri18. Both Saturday masks derive from 12 September, and the latest-model run has no completed result. Test the actual .5/.5 ensemble before promoting this experiment.

The event alignment hypothesis differs from fixed clock donor transfer, blanket per-day scaling and the existing prayer clock. Use a short, predeclared set of alignment strategies. Fit on training records only and infer the query day’s phase from visible cameras. If extended to forecast or hidden-future, implement a separate causal phase estimator that stops at now.

Retain the verified missing mixture while higher-value tests run. A single public probe can help when its result changes the next model choice. Four scalar scores cannot identify optimal mixture weights because they omit joint error patterns. Reserve slots for concrete improvements. The queued 11-07 batch uses five slots, and v38gpool by itself only affects the public recording.

## Reading the evidence appendices

The audit records confirmed defects, measured effects and source links. The ablation archive preserves every historical row, including failed and superseded interpretations. Score columns are comparable only when they use the same task, rows and reference. Code catalog entries describe intent from source docstrings, and a script’s presence does not certify a completed result. Record new results with the parent, exact slice, evaluation cohort, run provenance, metrics and disposition.


## Appendix A. Evidence audit

## Competition evidence audit — 7 November 2026

### Decision

The live Kaggle API confirms **0.715, rank 18**, versus **0.629 first** and **0.682 second**. The latest scored submission is v36shr. v38gpool and the four single-forecaster probes are not in the returned submission history. No submission was made during this audit.

There is no evidence-backed recipe in the workspace that can currently be promised to beat 0.629. The gap is 0.086 overall, or 0.344 summed across four equally weighted kinds. That is a substantial modeling gap, not something the existing shrinkage candidates close. The leader's method and per-kind scores are unknown.

The best next investment is a small, controlled investigation of **forecast validation mismatch and hidden-camera transfer**, with a separate Saturday decision. Preserve v36shr and the Saturday hedge v37sat as baselines. Do not spend all five slots automatically on the prepared batch.

### Scope and reproducible outputs

Read the main evidence documents, recorded session, experiment descriptions, selected implementations and results; scanned and hashed 436 files across docs, logs, experiments, scripts, src, configs, tests, modal_app, progress and submissions. Text scan covers 197 files. Validated all 62 submission CSVs. Inspected the 28,733-row bank, model coverage, recipe scores and selected submission differences. This is an evidence audit, not a line-by-line proof of every script or a retraining of every checkpoint. Model binaries and virtual environments were not exhaustively inspected.

Run `python scripts/audit_evidence.py` to reproduce the local audit. Outputs in `docs/audit_20261107/`:

- `file_inventory.csv`: file sizes and SHA-256 hashes.
- `text_scan.json`: text-file coverage, failure markers and log endings.
- `submission_checks.csv`: schema, IDs, finiteness and nonnegativity.
- `submission_deltas.csv`: actual changed rows by recording, kind and camera.
- `bank_coverage.csv`, `recipe_scores.csv`, `summary.json`: model coverage and rescoring evidence.

Verification: 13 existing tests passed across `test_score_replica.py`, `test_backtest.py`, `test_hidden_override.py` and `test_chronos_paths.py`. These existing tests do not cover the missing-prediction defect demonstrated by the audit. No production model code, configs or submission CSVs were modified. The backtest test regenerates its existing `logs/backtest_*.csv` reports.

Live source: https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/leaderboard ; authenticated Kaggle CLI leaderboard and submission history retrieved during this audit. Local rule snapshot: `docs/competition_pages_20261104.json`. The public webpage confirms an approximately 52% public / 48% private split. Recording-specific interpretation is supported by the saved Evaluation text and the unchanged public score after Saturday-only changes. Rule details and deadline were not independently refreshed in this audit.

### What actually earned the gains

| Change | Public result | Interpretation |
|---|---:|---|
| Initial LightGBM | 0.885 | Starting point |
| Prayer features + other test day's released training rows | 0.809 | Strong joint gain; not an isolated estimate for either component |
| TabPFN, Chronos ensemble, improved missing training and features | 0.752 | Multiple changes; strong recipe-level evidence |
| TabPFN forecasting, I–M hidden inputs, correlation gap features | 0.728 | Strong recipe-level evidence |
| Four-model forecast slot | 0.723 | Small confirmed gain over v10 |
| Missing blend: .4 GBM / .4 latest TabPFN / .2 Chronos imputer | 0.718 | Offline and public agree |
| Friday hidden / hidden-future reference shrinkage | 0.715 | Small gains, combined effect additive at displayed precision |

Keep the current diverse forecast mixture, TabPFN hidden models, prayer features, I–M inputs and same-day missing training. Gates, extra indiscriminate forecast models, Chronos hidden expert, deep imputers, naive same-week transfer, per-day median contexts and synthetic target-level jitter have negative evidence for their tested implementations. Do not repeat them unchanged. A failed implementation does not eliminate an entire model family forever.

### Findings that change our decisions

#### 1. Some earlier strategic conclusions are unsupported

`docs/leaderboard_story.md` infers the leader must have fixed Friday hidden B/G and likely used leaderboard probing. Neither follows from an aggregate score. Several kinds could improve jointly, or forecast could improve beyond our tested methods. There is no evidence to attribute the leader's result to probing or to predict that they will fall on the private board.

`experiments/exp_error_budget.py` calls a centered nine-minute median of observed labels a noise floor. This is a useful smoothing diagnostic that uses otherwise unavailable values; it is not an irreducible-error bound. Predictable high-frequency movement can beat a smoother, and unknown label noise is not measured by smoothing alone. The own-window median residual correction is likewise an oracle diagnostic, not an achievable gain forecast. The script's docstring says mean correction but its implementation uses a median.

The differing missing-task numbers in the narrative (roughly .58, .486 and .652) arise from different diagnostics/subsets. They do not justify declaring missing solved. Prioritize it below larger structural uncertainties, but do not assert there is zero remaining room.

#### 2. A confirmed scorer defect, but not the explanation for the saved recipe reversal

In `scripts/backtest_validation.py::copy_scores`, pandas sums skip missing prediction errors while retaining their reference errors. A two-row example scoring 1.0 becomes 0.5 when one prediction is NaN, and 0.0 when both are NaN. Future candidate scoring must fail on missing predictions for eligible truth/reference rows. Fix the evaluation cohort first, then score every candidate on exactly that cohort.

I checked all nine saved recipes: **zero missing predictions on labeled rows**. The forecast components of the four-model recipe also have full coverage on labeled forecast rows across every copy. Therefore this defect does not explain the historical forecast ranking reversal. Missing truths occur in several replica groups; report them explicitly rather than treating every bank row as a scored observation.

`scripts/score_replica.py::score` instead filters missing predictions, which allows different models to be scored on different row sets. Both scorers need explicit coverage checks. Production `stage_blend` also silently renormalizes available model weights and can fill absent outputs with the reference. This is a useful fallback but changes the recipe; require complete expected columns when comparing models.

#### 3. More masks are not more independent days

A/C/E all come from 11 September; B/D/F all come from 12 September. B and F are therefore one source-day observation under two masks, not two independent Saturday successes. The main backtest correctly aggregates copies by source day, but several experiment summaries emphasize counts of rehearsals. Hyperparameter choices and uncertainty estimates must leave entire source days out, including all masks. Forecast windows overlap too, so row-wise uncertainty would be too optimistic.

The older `src/cv2.py` explicitly builds one plaza profile from all training recordings before holding out train-recording folds. That includes held-out training-day information. It does not establish leakage in real test-day folds or every newer replica, but blanket statements that all validation is leak-free are too broad. Audit preprocessing per evaluation path.

#### 4. Config names do not fully describe submitted recipes

Custom builders directly patch submission CSVs. For example, v37sat's YAML has generic hidden-future weights of approximately one-third each, while its CSV changes Saturday D hidden-future to GBM alone. The generic pipeline has no recording-specific override implementing that change. The four-model forecast slot also depends on prepared cached prediction files; the YAML's Chronos paths alone describe fine-tuned Chronos.

Do not run `run.py all --config configs/v37sat.yaml` assuming it reconstructs the existing final candidate. Add a build manifest with parent CSV hashes, prediction hashes, model versions, seed list, exact builder command and overrides. Rebuild to a new output and verify equality before replacing any candidate.

Actual CSV checks confirm:

- v36shr vs v27ms changes Friday hidden B/G and hidden-future B/G only.
- v37sat vs v36shr changes **162 Saturday D hidden-future rows only**.
- v38gpool vs v36shr changes **280 Friday hidden G rows only**, mean absolute change about **0.578 people**. It cannot improve Saturday as currently built.
- v35lk changes the intended 89 missing rows, but scored **0.804**. Retire both leak variants from final consideration.
- All four prepared forecast probes change Friday forecast rows only.

#### 5. A newer Saturday result exists, but is not ready to promote

`logs/weekday_d_v2.csv` shows same-weekday x3 context improves D hidden from **.7201 to .6696** on B and **.7157 to .6911** on F. Their average change is approximately **-.0376 in the hidden kind**. If that improvement held for the deployed model and target day, the mechanical overall effect would be about -.0094. This is not a private-score prediction.

Both masks use the same Saturday source. The Friday controls worsen under x3 (C .5698 to .5905; Fri18 .5447 to .5889). The latest-model log contains only startup output, with no completed result CSV visible. The deployed hidden baseline averages v2 and latest, so single-model gains cannot be directly assigned to that ensemble. Complete matched-baseline, multi-seed, ensemble-level evaluation before using this lead. The main ablation log has not incorporated these results.

#### 6. Forecast validation still samples a different problem

The archived validation comparison gets 4/5 large public changes right; increasing masks does not improve that. All checks prefer v10 to the four-model mixture, whereas public prefers the mixture. This establishes a domain mismatch, not that offline validation is universally useless.

The raw files and saved page disagree on row counts. The assertion that exactly 645 submitted rows are unscored is a hypothesis; stale documentation is another explanation. Do not delete or deprioritize rows on this basis.

### Prioritized work plan

| Priority | Work | Required evidence before promotion |
|---|---|---|
| 0 | Strict scoring coverage; immutable submission manifests; reconcile raw experiment outputs with the summary | Current baseline reproducible, no silent recipe changes, same evaluation rows |
| 1 | Diagnose forecast mismatch using cached tasks and predictions | Compare real forecast origins vs validation origins: preceding blank duration, age of last observation, missingness, camera availability, level/trend and prayer phase; quantify support overlap and score matched slices without tuning to public labels |
| 2 | Finish same-weekday D hidden experiment | Both TabPFN versions, matched seeds and deployed .5/.5 ensemble; report source-day results, separate Saturday evidence from Friday controls; reserve as a hedge if evidence remains one Saturday |
| 3 | New hidden-camera transfer test: align recordings by visible-camera event progression | Infer rise/peak/decay timing from visible cameras only; use aligned donor features alongside production features; test B/G and D with whole source days held out |
| 4 | Targeted forecast model test after mismatch analysis | One change addressing the measured mismatch, evaluated at test-like origins with causal inputs; compare to v36shr forecast, not an obsolete single-model baseline |

Priority 3 differs from the failed fixed-clock donor copy, global day-scale correction and generic prayer-time features: the hypothesis is that the same prayer clock can correspond to different actual crowd-flow phases. The existing logs show lead/lag signal and within-day hidden shape errors, but do **not** prove that adaptive alignment will improve prediction. Treat it as a falsifiable experiment, with a small fixed set of alignments learned from training days. For forecast/hidden-future, phase estimation must stop at `now`; full-day alignment is only appropriate for hidden/missing tasks under the recorded input rules.

Metric-aligned weighting has already been tried (`experiments/exp_weights.py`), so it is not an untouched new idea. TabPFN inference already requests the median; merely changing mean to median is also not new. Avoid presenting these as unexplored breakthroughs.

### Submission policy for the next round

Do not run `scripts/submit_1107.ps1` automatically: it consumes all five slots on v38gpool plus four diagnostic probes, regardless of intermediate scores. There is no new scored result from that batch in the API history retrieved here.

If seeking a modest immediate public gain, v38gpool is the available isolated candidate, but its benefit is unverified and Friday-only. It is not a path to closing .086 by itself. Keep Saturday's candidate separate.

For forecast diagnosis, choose a single family probe only when its answer will change the next experiment; inspect the result before choosing another. Four scalar single-model MAEs cannot determine optimal blend weights because they do not reveal joint residual signs. Prefer a concrete candidate addressing the measured mismatch over a full diagnostic batch. Reserve at least two daily slots for follow-ups.

Record public changes as paired evidence on one fixed recording. A .001 change is a real displayed-score difference, not automatically random leaderboard noise; uncertainty concerns transfer to other recordings and rounding. v10 vs v11 is not a repeated identical run because the recipe changed.

For final selection, v36shr is the public-confirmed baseline and v37sat is a plausible Saturday D hidden-future hedge. Neither has an observed private score. Keep the Saturday forecast mixture conservative until new evidence warrants changing it. The strongest route to first is a transferable structural gain, and the current evidence does not yet establish one.


## Appendix B. Complete historical ablation record

**Historical archive.** The current interpretation in the main handbook supersedes claims here about the leader, saturation, noise floors, validation independence and readiness to submit. The stale JSON best-public field is not authoritative.

## Ablation log: what worked, what didn't, what to optimise

One place for every experiment (2026-11-01 to 2026-11-05). Machine-readable copy: `docs/ablation_log.json` (regenerate with `python scripts/ablation_json.py`)
(add a row here for every new experiment, then regenerate). Scores: **lower is better**; 1.0 = the host's simple reference.

How to read the evidence columns:
- **Public** = Kaggle public leaderboard. The strongest evidence, but noisy (one recording; missing and hidden-future
  have under 500 rows each, yet each counts 25%). Differences under ~0.003 are noise (v10 vs v11, same recipe: 0.002).
- **Test-day val** = the two real test days, each camera hidden / gapped in turn (cv2 folds). Best offline proxy;
  tracks public with a steady offset of about +0.14, but small gains often do NOT carry over.
- **4-day val** = test-day folds + 2 replica days (training days cut like the test). Used for leave-one-day-out fits.
- **Decision**: ✅ kept, ❌ dropped, ⏳ waiting for a public score, ➖ no effect.

---

### 1. The public-leaderboard chain (cleanest evidence)

Each row changes one recipe against its parent. This is the only list that measures what the leaderboard rewards.

| submission | parent | what changed | public | vs parent | verdict |
|---|---|---|---|---|---|
| lgbm_v1 | - | per-kind LightGBM, log target | 0.885 | - | baseline |
| lgbm_v3 | v1 | + prayer-time features, + train on the other test day | 0.809 | **-0.076** | ✅ |
| ens_v4 | v3 | 3-seed LightGBM + CatBoost per kind, 6x simulated gaps | 0.818 | +0.009 | ❌ (kept the ensemble later; public noisy then) |
| ens_v5 | v4 | missing correction shrunk 0.5 | 0.819 | +0.001 | ➖ |
| ens_v6_chr | v5 | hidden lead/lag + plaza features, 50% fine-tuned Chronos-2 forecast | 0.810 | -0.009 | ✅ |
| v9 | v6 | TabPFN for hidden / hidden-future, 4-seed TSMixup Chronos, same-day missing training, low-rank gap features, hidden ranks | 0.752 | **-0.058** | ✅ |
| **v10** | v9 | same-day correlation gap features, TabPFN forecaster (gbm .1 / Chronos .5 / TabPFN .4), cameras I-M as hidden inputs, TabPFN for missing | 0.728 | **-0.024** | ✅ |
| v11 | v10 | 5-bag TabPFN forecast + 3-minute-median labels | 0.730 | +0.002 | ➖ noise |
| v12 | v10 | replica-tuned: test-shaped rows, test gap lengths, Chronos gap fill, **no Chronos forecast** | 0.745 | +0.017 | ❌ |
| v16full | v10 | forecast gate v2, missing gate + Chronos imputer, 3-seed hidden TabPFN, v13 hidden/hf weights | 0.737 | +0.009 | ❌ |
| v20 | v16 line | gates + noise-aware missing gate + 0.4 Chronos hidden expert | 0.757 | +0.029 | ❌ |
| v21zs | v10 | zero-shot instead of fine-tuned Chronos (forecast only) | 0.734 | +0.006 | ❌ fine-tuning helps |
| v21hx | v10 | + 0.4 cross-day Chronos hidden expert only | 0.741 | +0.013 | ❌ eliminate |
| v21fg | v10 | + forecast gate v2 only | 0.749 | +0.021 | ❌ eliminate gates |
| **v22fm** | v10 | forecast foundation-model slot = mean of fine-tuned Chronos, zero-shot Chronos, TimesFM-2.5, Moirai-2 | **0.723** | **-0.005** | ✅ |
| v23a | v22fm | 7 forecasters averaged (+ Bolt, Moirai-large, Moirai-MoE) | 0.730 | +0.007 | ❌ more zero-shot models hurt |
| v23c | v22fm | forecaster weight 0.5 -> 0.65 | 0.735 | +0.012 | ❌ |
| **v27ms** | v22fm | missing weights gbm .4 / TabPFN-latest .4 / Chronos gap filler .2 | **0.718** | **-0.005** | ✅ best until v36shr (validation predicted -0.006) |
| v26 | v22fm | forecast average + TiRex, Toto, multivariate Chronos | 0.724 | +0.001 | ➖ |
| v28_23d | v27ms | FM forecast weight 0.5 -> 0.35 (other side of v23c) | 0.718 | 0.000 | ➖ no effect: FM weight 0.35-0.5 is flat on public (0.65 hurt); keep v27ms |
| v30cf | v27ms | + 0.3 x blind change model on hidden-future (other cameras' movement + prayer clock; src/change_model.py) | 0.719 | +0.001 | ➖ no public gain (offline said -0.009; Friday hf = 33 windows on cameras B, G, chance spread ±0.04-0.06 per kind, so inconclusive rather than refuted). Saturday is unaffected: camera D never used the change model |
| v31sat | v30cf | SATURDAY only: forecast gbm .1 / fine-tuned Chronos .2 / TabPFN v2 .7, camera D hidden-future = GBM alone | 0.719 | 0.000 | ✅ as designed: identical to v30cf on public, so the public board holds no Saturday rows (split confirmed a 2nd way); final-pick candidate |
| probe_fc | v27ms | PROBE: Friday forecast holes = host reference (verified equal to sample_submission to the digit) | 0.789 | +0.071 | 📏 v27ms Friday forecast = 1 - 4 x 0.071 = **0.716** (±0.006 from rounding) |
| probe_ms | v27ms | PROBE: Friday missing holes = host reference (linear interpolation; max 0.0005 from sample_submission) | 0.794 | +0.076 | 📏 v27ms Friday missing = **0.696** (±0.006); hidden + hidden-future therefore average **0.730** |
| v32tabfri | v30cf | FRIDAY forecast = gbm .1 / fine-tuned Chronos .2 / TabPFN v2 .7 (v31sat's Saturday recipe) | 0.730 | **+0.011** | ❌ real-hole forecast **0.760** vs 0.716: the TabPFN-heavy recipe is the WORST of the three recipes on real holes although the best offline (0.581 vs 0.658). v31sat's Saturday forecast is reverted -> v33sat |
| v35lk | v27ms | 89 missing rows (54 Fri, 35 Sat) = donor counts recovered by inverting the sample's hidden-camera scaling (forum post 2026-11-05) | 0.804 | **+0.086** | ❌ TRAP: Friday missing 0.696 -> ~1.04. The sample's hidden rows at the donor's missing minutes were NOT built from the scoring truth (the inversion is exact on released minutes only). Never use; the leader's 0.639 is not this |
| probe_h | v27ms | PROBE: Friday hidden holes = host reference | 0.763 | +0.045 | 📏 Friday **hidden = 0.82**, hidden-future = 1.460 - 0.82 = **0.64** (±0.006). Hidden B/G is the worst kind: only 18% better than "best visible camera x scale" |
| **v34hfshr** | v27ms | Friday hidden-future = 0.8 x v27ms + 0.2 x host reference (shrink) | **0.717** | -0.001 | ✅ tiny gain (hf kind 0.64 -> 0.636), direction as offline (G22). New best |
| v34hshr3 | v27ms | Friday hidden = 0.7 x v27ms + 0.3 x host reference (shrink) | 0.716 | -0.002 | ✅ hidden kind 0.82 -> 0.81; smaller than the Friday replica promised (-0.046 on the kind) but positive. Combined file v36shr (both shrinks) expected ~0.715 |
| **v36shr** | v27ms | Friday hidden shrink 0.3 + Friday hidden-future shrink 0.2 (both shrinks together) | **0.715** | -0.003 | ✅ **current best**, exactly the sum of the two single readings; base for the Saturday final (v33sat recipe on top) |

**What the chain says**
- Big wins came from **data and model families**, not tuning: prayer features (-0.076), TabPFN + training on the
  other test day (-0.058), TabPFN everywhere + I-M cameras (-0.024).
- Every **gate / expert / reweighting** chosen on validation **lost** on public (v12, v16full, v20, v21fg, v21hx).
- **Averaging diverse forecasters** is the one tuning-level change that won (v22fm).
- **Friday per kind (v27ms, read from the three probes, 2026-11-05/06)**: forecast **0.716**, missing **0.696**, hidden **0.82**,
  hidden-future **0.64** (probe_h 2026-11-06). Missing matches the offline
  figure (0.707) exactly; forecast is 0.07 worse than offline (0.647); hidden/hf are 0.2 worse than the all-camera
  offline average (0.53) but in line with the B/G/D-only rehearsals (0.62-0.78): B and G are simply hard cameras. So the
  +0.14 offline-to-public offset lives in hidden/hf and forecast, not in missing. Leader 0.678 = 0.16 summed over the
  kinds below us; missing is near its floor (G14), so that gap can only come from forecast and hidden/hf.
- **Forecast slot on REAL Friday holes** (score of the forecast kind, from the one-kind public pairs; weights = gbm /
  fine-tuned Chronos / zero-shot models / TabPFN v2): v22fm (.10/.125/.375/.40) **0.716**, v28_23d (.15/.09/.26/.50)
  **0.716**, v10 (.10/.50/0/.40) 0.736, v26 (7-model average at .5) 0.740, v32tabfri (.10/.20/0/.70) 0.760,
  v23c (.05/.16/.49/.30) 0.764, v23a (7 models at .5) 0.764. A bowl whose floor is the v22fm mixture; every offline
  check orders these recipes the other way round (fold: v10 0.567 < TabPFN-heavy 0.581 << v22fm 0.658). So no offline
  rehearsal may decide the forecast slot; the single-model probes of 2026-11-06 give the bowl's corners.

---

### 2. Offline ablations by layer

#### A. Validation design (how we measure)

| # | experiment | result | decision |
|---|---|---|---|
| A1 | random-row CV (train days) | CV 0.82 vs public 0.89; misleading | ❌ |
| A2 | cv2: 8 folds, held-out recordings | test-day folds honest, train-day folds optimistic | ✅ test-day folds |
| A3 | replica days (training days masked like the test) | matches public LEVEL (0.735 vs 0.730), not model choices (v12 failed) | ➖ level only |
| A4 | 4-day bank (2 replica + 2 test-day folds), leave-one-day-out | offset +0.14 to public, same ranking for big changes; small gains do not transfer (v20 est 0.703 -> 0.757) | ✅ with care |
| A5 | bug: hidden reference could pick a camera not visible that day | fixed 2026-11-01 | ✅ |
| A6 | real missing gaps vs simulated (length, camera, time) | they match (median 9 vs 10 min) | ➖ not the cause |
| A7 | bank v2: 8 masked copies of the 2 train days (swapped hidden cams, +15 min nows) + 4 short pieces, every model per copy (docs/validation_v2.md) | on the same 8 public recipes: test days only, old 4-day and new 8-copy checks ALL get 4/5 big changes right, rank corr 0.73; + short pieces 0.68. Every check calls v10->v22fm (FM average) worse, public says better | ❌ no better than test-day folds: stop investing in validation design; forecast-slot decisions = public probes only |
| A8 | public benchmark (docs/public_benchmark.md): exact per-kind public deltas from 25 one-kind submission pairs; real test has only 180 forecast windows, 33 hf windows, 3 hidden camera-days, 49 missing gaps | public chance spread per kind: forecast ±0.04-0.06, hf ±0.04-0.06, missing ±0.03-0.04; v27ms missing agrees with offline, forecast v22fm-vs-v10 disagrees by 2-2.5 spreads; v30cf offline -0.036±0.012 (99.9%) | ✅ use scripts/benchmark.py; how public/private is split decides public-vs-offline trust (1 probe can tell) |

#### B. Training-data structure

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| B1 | train on the OTHER test day's released rows (rules allow) | all | part of v3 -0.076 | ✅ |
| B2 | same-day (transductive) simulated gaps, x3 | missing | 0.914 -> 0.836 (test-day) | ✅ |
| B3 | test-shaped training rows (mask_aug) | fc / hf / missing | helped replica, not public (v12) | ❌ |
| B4 | test gap-length distribution | missing | helped replica only | ❌ |
| B5 | same-week weighting x3 (other test day) | hidden-future GBM | test days 0.681->0.659, 0.606->0.581; replica 09-12 worse | ➖ candidate |
| B6 | same-week flag column for hidden TabPFN | hidden | A-H inputs: 0.530 -> 0.463 (7/10); production moves only ~2% because cameras I-M already mark test-week rows | ➖ (v29wk built) |
| B7 | other test day repeated 3x in TabPFN context | hidden | 0.552 -> 0.632 | ❌ |
| B8 | TSMixup augmentation for Chronos fine-tune | forecast | alone 0.666 -> 0.621 | ✅ |
| B9 | outside datasets (Melbourne, Milan, PEMS) | - | reviewed, never used (rules unclear) | not tried |

#### C. Features

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| C1 | Umm al-Qura prayer-time features | all | CV 0.823 -> 0.796; public -0.076 with B1 | ✅ |
| C2 | hidden lead/lag (±5/10/20) + plaza features | hidden | 0.83 -> 0.76 | ✅ |
| C3 | hidden camera ranks | hidden | small gain | ✅ |
| C4 | low-rank completion gap feature | missing | 0.978 -> 0.960 | ✅ |
| C5 | same-day correlation-weighted gap features | missing | 0.798 -> 0.741 | ✅ |
| C6 | cameras I-M as hidden inputs | hidden | 0.533 -> 0.501 | ✅ |
| C7 | PCA / shares of plaza | hidden | no gain | ❌ |
| C8 | day-scale features | hidden / hf | hidden mixed, hf worse | ❌ |
| C9 | long lags ±30-60 | hidden | worse | ❌ |
| C10 | DFM / Kalman gap feature | missing | worse 4/4 | ❌ |
| C11 | 3-minute-median (denoised) labels | forecast | +0.002 public (noise) | ➖ |
| C12 | hidden-camera share-of-plaza target (lit review; TabPFN predicts log share of the visible total) | hidden | 0.552 -> 1.672, better in 1/13 cases; busy cameras blow up (A 0.35 -> 5.6); 50/50 with base 1.014 | ❌ |

#### D. Models / backbones

| # | model | kind | result (test-day val unless noted) | decision |
|---|---|---|---|---|
| D1 | LightGBM + CatBoost ensemble | all | backbone of every version | ✅ |
| D2 | TabPFN v2 + latest | hidden, hf, forecast, missing | real B/G/D hidden 0.995 (GBM) -> 0.624 | ✅ |
| D3 | Chronos-2 fine-tuned, TSMixup, prayer covariates, 4 seeds | forecast | 0.601; public: zero-shot instead +0.006 | ✅ |
| D4 | Chronos-2 seeds 5-7 | forecast | 4 seeds 0.601, 5-6 seeds 0.598, 7 seeds 0.603 | ➖ plateau |
| D5 | median instead of mean of seeds | forecast | 0.605 vs 0.601 | ❌ |
| D6 | zero-shot FMs: Chronos-2, Bolt, TimesFM-2.5, Moirai-2, Moirai-large, Moirai-MoE, TiRex, Toto | forecast | all 0.97-1.04 alone; averaging them helped public (v22fm) | ✅ in the average |
| D7 | multivariate Chronos-2 (other cameras as covariates), zero-shot | forecast | 0.966; in v26 public +0.001 | ➖ |
| D8 | TiRex fine-tuned | forecast | 0.962 | ❌ |
| D9 | Moirai-2 fine-tuned with prayer covariates | forecast | 0.843 (no covariates 0.946); blends worse than Chronos alone | ❌ |
| D10 | Chronos-2 zero-shot with prayer covariates | forecast | 1.006 (covariates only help after fine-tuning) | info |
| D11 | Chronos-2 two-way gap filler, other cameras as covariates (chronos_ms_ft) | missing | +0.2 in blend 0.789 -> 0.770 (4/4) | ✅ (v27ms) |
| D12 | univariate FM gap fill (4 FMs) | missing | 1.18-1.55, worse than interpolation | ❌ |
| D13 | deep imputers SAITS / BRITS / ImputeFormer | missing | overfit: held-out 1.77-2.82 | ❌ |
| D14 | cross-day Chronos-2 hidden expert | hidden | val 0.681 -> 0.644; public +0.013 | ❌ |
| D15 | hidden-future FM expert | hf | 0.633 -> 0.645 | ❌ |
| D16 | TabICLv2 | hidden | 0.610 vs TabPFN 0.552; mean 0.563 | ❌ |
| D17 | Chronos 600-min inference context; LoRA; 3000 steps | forecast | worse / 2 of 4 days | ❌ |
| D18 | same-day TabPFN forecast context | forecast | fail (4.7 GPU-h) | ❌ |

#### E. Blending / weights

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| E1 | fixed per-kind weights (v10) | all | public 0.728 | ✅ base |
| E2 | gated experts (camera group x level) | forecast | val 0.554 -> 0.528; public +0.021 (v21fg) | ❌ eliminate |
| E3 | gates for hidden / hf / missing; noise-aware missing gate | various | val small gains; public lost (v16full, v20) | ❌ |
| E4 | gate v3 (extra simple experts, horizon bins, scale) | fc/hf/hidden | ties or loses | ❌ |
| E5 | free LightGBM stacker | forecast | overfits | ❌ |
| E6 | per-horizon weights, online per-day weights | forecast | no gain | ❌ |
| E7 | hidden/hf weights picked on B/G/D subset + replica (v13) | hidden/hf | public +0.020 vs v10 weights | ❌ use all-camera test-day folds |
| E8 | leave-one-day-out fixed weights, missing | missing | gbm .4 / latest .4 / Chronos gap .2 wins every fold, 4/4 days (0.823 -> 0.799 mean); public 0.723 -> 0.718 | ✅ v27ms |
| E9 | same refit for hidden / hidden-future | hidden/hf | current weights already best | ➖ keep |
| E10 | half fitted / half equal weights (lit review) | all | never beats the better of fitted or current | ❌ |
| E11 | linear interpolation as an extra expert | missing | hurts (0.728 -> 0.753) | ❌ |
| E12 | FM forecast weight 0.65 / 7 zero-shot models / + TiRex, Toto, mv Chronos | forecast | public +0.012 / +0.007 / +0.001 | ❌ v22fm's 4-model slot at 0.5 stays |

#### F. Corrections / post-processing

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| F1 | missing correction shrink 0.5 | missing | public +0.001 | ❌ |
| F2 | week calibration from the other test day | hidden / hf | per-camera bias does not repeat within the week | ❌ |
| F3 | B/G/D scale-up | hidden | LODO scale 0.681 -> 0.697 | ❌ |
| F4 | day-level scale correction, online bias correction | various | no gain | ❌ |
| F5 | short-gap interpolation gating | missing | threshold-sensitive | ❌ |
| F6 | COSA-style recent-error correction (lit review) | forecast / hf | **not possible here**: the hidden camera is never observed; forecast targets of the previous `now` fall inside the 30-min blank | not applicable |

---

### 3. What to eliminate, keep, optimise

**Eliminate (lost on public or clearly worse offline)**: gates of any kind, the Chronos hidden expert,
replica-tuned weights, test-shaped training rows, deep imputers, univariate FM gap fill, TabICL, extra Chronos seeds,
fine-tuned TiRex / Moirai as forecasters, half-shrunk weights.

**Keep (won on public)**: prayer features, training on the other test day, TabPFN (hidden / hf / forecast /
missing), fine-tuned TSMixup Chronos-2, cameras I-M as hidden inputs, same-day gap training, averaged FM forecast slot.

**Optimise next (ranked by expected gain x evidence)**
1. Missing weights (v27ms): CONFIRMED on public 0.718 (validation's leave-one-day-out fixed weights transferred).
2. Forecast FM slot: more models and higher weight both lost; the lower weight (v28_23d, 0.35) tied 0.718. FM-weight axis is exhausted: stop tuning it.
3. v28_23a / v28_23c / v28_26 are now pointless (their forecast parts lost); v28_23d scored 0.718 (tie).
4. Hidden: share-of-plaza target failed (C12); no validated idea left beyond current TabPFN.
5. Hidden-future: weights are saturated; the change model (G9) won offline but not on public (v30cf +0.001). No idea left for Friday B/G; Saturday D uses GBM alone (v31sat).
6. Friday per-kind reading (probes): forecast 0.716, missing 0.696, hidden/hf ~0.73. The 0.04 to the leader must come from forecast and hidden/hf; missing is at its floor.

**Where the remaining error is** (test-day val, v10 recipe): forecast 0.55, hidden 0.50, hidden-future 0.56,
**missing 0.73** (worst; noise floor about 0.58).

---

### 4. Running / next

| experiment | status |
|---|---|
| C12 hidden share-of-plaza target | done: rejected |
| v23a, v23c, v27ms, v26 public scores | done 2026-11-04: v27ms 0.718 best |
| v30cf, v31sat, probe_fc, probe_ms public scores | done 2026-11-05 03:03: 0.719 / 0.719 / 0.789 / 0.794 (chain table); 1 slot left on 2026-11-05 |
| v32tabfri (Friday forecast = TabPFN-heavy, the Saturday recipe of v31sat) | done 2026-11-05 10:22: public 0.730 (+0.011) -> real-hole forecast 0.760; public is right, offline is wrong about the forecast slot. v31sat's forecast reverted (v33sat) |
| 2026-11-06 state | probe batch did NOT run (task never registered); 5 slots free. Board: leader 0.639 (jumped from 0.678 on 11-05 22:00), we 0.718 = 16th |
| G22 shrink toward the host reference (offline bank, scripts in chat 2026-11-06) | forecast worse at every weight; hidden worse on easy days, better on the hard replica 09-11 (0.871 -> 0.825 at 30%); hidden-future on Sat B/G 0.640 -> 0.620 at 20%. Built v34hfshr / v34hshr / v34fcshr (scripts/build_v34shr.py), one change each vs v27ms, Friday only; not submitted |
| G23 shrink toward the host reference for CAMERA D (Saturday final), 4 D rehearsals (Fri18 fold, copies B, C, F) | hidden: a=0.1 worse on 3 of 4 (0.637->0.650, 0.559->0.571), hf (GBM alone): worse on 3 of 4 at every weight | ❌ no shrink on Saturday D: v37sat = v36shr Friday + v33sat Saturday (D hf = GBM alone), built + checked, public will read 0.715 |
| G24 POOLED hidden context (experiments/exp_pooled_hidden.py, TabPFN v2): one context over all (recording, target camera) pairs on a fixed 162-feature template + the test day's own visible cameras as labelled rows; 3 variants (pool / pool_tgt / pool_td) vs prod, rehearsals A, E (Fri 09-11 B+G hidden), D (Sat 09-12 B+G hidden), Sat19 fold | mean over 8 (rehearsal, camera) cells: prod 0.771, pool 0.818, pool_tgt 0.848, pool_td 0.876. Camera B WORSE everywhere (A 0.829->1.008, E 0.789->0.907, Sat19 0.566->0.729). Camera G BETTER on both Friday rehearsals (A 1.003->0.903, E 0.836->0.705), neutral on D (0.708->0.713), worse on Sat19 (0.794->0.892). Test-day rows in the context add nothing (pool_td never best). G is 30% of the Friday hidden reference error, B 70% | ❌ pooled context as a replacement: NO-GO (gate was -0.04 on B and G, no harm elsewhere). Follow-up (per-row preds, logs/pooled_hidden_{v2fri,latestfri}_preds.pkl): G-only hybrid, pooled weight monotone (w=1 best) for both versions; latest pool G A 0.869 / E 0.679 vs prod-latest 0.919 / 0.727. Measured against the v36shr recipe (v2+latest average, 0.3 shrink to ref) the Friday hidden KIND moves A 0.826->0.821, E 0.794->0.774 (G-only 0.879->0.864, 0.796->0.729); without the shrink the gain is bigger (A 0.872->0.849, E 0.807->0.782) because the shrink already took part of it. Expected overall -0.001..-0.005 (0.715 -> ~0.711-0.714): small but the only Friday-hidden lever left. 🔨 v38gpool = v36shr with Friday hidden G model swapped for pooled (v2+latest, 3 seeds each), shrink kept (scripts/build_v38gpool.py); hf + Saturday untouched. Built + checked 2026-11-06 17:00 (rerun after a low-memory stop): 280 Friday hidden G rows changed, mean |shift| 0.58 people on values ~10, pooled vs production corr 0.975. Ready for 11-07 slot 1 (public reads the Friday hidden change x1/4) |
| G25 PER-DAY hidden models + cross-day MEDIAN (experiments/exp_perday_median.py, TabPFN v2): one context per training day (only 6 days carry B/G), test day predicted per day, then median / mean / 20% trimmed mean / Friday-only median / 0.5 mix with prod; rehearsals A, E, D, Sat19 | mean over 8 cells: prod 0.771, mix50 0.840, pd_mean 0.938, pd_trim 0.948, pd_med 0.966, fri_med 0.981. Worse on every cell except Sat19 G (0.794 -> 0.714 for the median), e.g. A cam_B 0.829 -> 1.331 | ❌ NO-GO. Per-day contexts (~600 rows) are far too small; the day-level uncertainty is not fixed by robust aggregation over 6 days. Pooling days is what works; the unknown Friday level of B stays unobservable |
| G27 SAME-WEEK PARTNER hidden context (experiments/exp_partner_hidden.py, TabPFN v2): partner = nearest other day with the target visible (rehearsals A, E: Fri 09-11 <- Sat 09-12; D and Sat19 <- 09-12/09-05); partner-only, all days + partner x3, 0.5 mix | mean over 8 cells: prod 0.771, up3 0.801, mix50 0.877, partner 1.009. Friday <- Saturday partner is much WORSE (A cam_B 0.829 -> 1.332 alone, 0.892 up3); Saturday <- Saturday helps a little (Sat19 cam_B 0.566 -> 0.544 up3, cam_G 0.794 -> 0.774) | ❌ NO-GO for Friday 18 <- Saturday 19 (the leader's 0.629 is not this). Same-WEEKDAY matters, adjacency does not. Weak Saturday-D lead: weight Saturday training days up for Saturday D hidden; needs the 4 D rehearsals before use |
| G26 LEVEL-JITTER synthetic augmentation for hidden (experiments/exp_level_jitter.py): each training day's target rows duplicated 3x with a random day-level shift exp(N(0, sigma)), sigma 0.1/0.2/0.35, TabPFN v2 | rehearsal A: cam_B 0.829 -> 1.205 / 1.288 / 1.510, cam_G 1.003 -> 1.207 / 1.231 / 1.259; stopped after A (clear no-go) | ❌ synthetic level noise only blurs the context. Also checked 2026-11-07: an ORACLE single day-scale per camera only moves the Friday hidden kind 0.884 -> 0.859 (A), 0.802 -> 0.765 (E): the Friday B/G error is the within-day SHAPE, not the day level |
| LEADERBOARD 2026-11-07 01:25: 1st 0.629, 2nd 0.682, 3rd-17th 0.695-0.714, us 18th 0.715; no public notebooks besides the starter | 0.629 needs ~0.34 off the kind sum; only Friday hidden B/G (0.81, floor 0.52-0.55) has that room | analysis in docs/leaderboard_story.md: most likely board probing of Friday B/G shape (no value on the Saturday private board), else a same-week Friday<-Saturday signal we have not tested on the real Friday |
| SCORING NOTE 2026-11-07 (forum post by another competitor, host not yet answered): two single-kind changes vs the sample scored 0.976 each but combined 0.961, not the additive 0.952 | our own chain IS additive at the 0.001 level: v34hfshr 0.717 (-0.001), v34hshr3 0.716 (-0.002), both together v36shr 0.715; probe_fc / probe_ms / probe_h readings sum consistently to 4 x 0.718 | ⚠️ a sum-of-absolute-errors metric cannot be non-additive over disjoint rows, so either the poster's files differ or the metric has a nonlinear step (cap / per-hole aggregation). Keep reading probes as one-kind differences but treat the implied kind scores as approximate for large deltas; verify with one combined probe (fc + ms) only if a slot is spare |
| LEAK, REFUTED on public (v35lk 0.804) (public forum post by A.Abbas 2026-11-05, verified): sample hidden rows = one donor camera x fixed scale (B=0.8581xD, G=0.0312xE on Friday; D=1.1654xB on Saturday; residual <= 0.0006). Donor MISSING holes under a hidden row invert to the true count: 54 Friday + 35 Saturday rows (data/cache/leak_missing_recon.csv). Hidden-future sample rows = donor's last value before now (no forecast leak) | est. Friday missing 0.696 -> ~0.40 (public ~0.645), Saturday missing ~0.72 -> ~0.58 (~ -0.035 final). The leader's -0.039 jump fits this. Built v35lk (v27ms + 89 rows) and v35lksat (v33sat + 89 rows), scripts/build_v35lk.py; SUBMISSION IS THE USER'S DECISION (rules: code checked; "ethical" competition) Forum follow-up 2026-11-07 by the original poster confirms the mechanism: when the primary donor is missing the sample switches to the first available of F, A, D with THAT camera's own ratio, so the 89 rows (70 from F, 19 from A) are rescaled fallback counts, not recoverable truths |
| single-forecaster probes for 2026-11-06 (scripts/build_fc_probes.py): probe_fc_tab, probe_fc_chft, probe_fc_gbm, probe_fc_zs (Friday forecast = one model alone), probe_h (Friday hidden = host reference) | built + checked 2026-11-05; scripts/submit_1106.ps1 + schedule_1106.ps1 ready; needs user OK. Reading: model's real-hole forecast = 0.716 + 4 x (public - 0.718). Offline Fri-18 fold for comparison: gbm 0.683, ft Chronos 0.626, TabPFN v2 0.608, zero-shot mean 0.960; recipes v27ms 0.658 / v10 0.567 / TabPFN-heavy 0.581, yet public says v27ms 0.716 < v10 0.736: the fold mis-measures at least one family on real holes |

#### Big bet: fine-tuning TabPFN (2026-11-04, spike = throwaway code in experiments/exp_sameweek_tabpfn.py)

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| D19 | TabPFN v2 fine-tuned per case (tabpfn.finetuning, 30 epochs, lr 1e-5, MSE or MAE loss) | hidden | base 0.552, ft 0.556, ft-MAE 0.555; fits in 4.3-4.9 GB; **under-trained**: ~2000 rows = 1 chunk per epoch = ~30 steps total | inconclusive |
| D20 | same with 512-row chunks, 100 epochs, lr 5e-5, MAE loss | hidden | all 0.552 -> 0.553; real B/G/D 0.780 -> 0.718 but per case very unstable (C -0.18 / +0.14, H +0.13, A +0.14 on 09-19; 4 cases stopped early = unchanged); better in 4/13 | ❌ unstable as single-case fine-tuning |

#### "If we knew X" checks (2026-11-04, real test-day folds unless noted; experiments/exp_error_budget.py, exp_level_oracles.py)

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| G1 | error budget v27ms: ours / level-fixed / noise floor | all | forecast 0.647/0.249/0.177, hf 0.559/0.284/0.182, hidden 0.501/0.444/0.264, missing 0.707/0.505/0.486; headroom 0.33 pts, mostly LEVEL (except hidden = shape) | info: aim at forecast + hf |
| G2 | forecast: exact current level, no change | forecast | 0.882 (ours 0.717 on same rows): current-level noise is NOT the problem | info |
| G3 | forecast: past-only level x TRUE 15-min change | forecast | 0.517: predicting the change is the whole gap (~0.05 final pts) | info |
| G4 | median of last 5 min as current level | forecast | 1.095 (worse than last value): the crowd moves fast | ❌ |
| G5 | prayer-clock change template (typical change at this point of the prayer cycle, other days) | forecast | 0.955 / 0.989 per camera; blended with ours 0.748-0.798 (worse) | ❌ |
| G6 | fine-tuned MULTIVARIATE Chronos-2 (all cameras jointly) vs univariate, same 2 seeds, replicas A/B | forecast | A 0.676 vs 0.670, B 0.776 vs 0.716 (worse) | ❌ drop the "one multivariate Chronos" bet |
| G7 | crowd flow: does camera X's last 10-min change predict camera Y's next 15 min beyond Y's own trend? (all released rows) | forecast/hf | yes, into B and G: A, E, F, D lead B/G by ~5-7 min (partial corr 0.30-0.36); a pooled linear model does not transfer (links are camera-specific) | ✅ signal exists (B, G = Friday's hidden cameras) |
| G8 | "change model": LightGBM on the 15-min log change (prayer clock, all cameras' 5/10-min changes, own trend, same-day previous-prayer change), ramp shape; test day held out (experiments/exp_change_model.py) | forecast | alone 0.831 vs ours 0.712; blend hurts. "Blind" version (no own-camera features) 0.767, blend 0.2 -> 0.707 (-0.005) | ➖ forecast: small |
| G9 | same blind change model for hidden-future: level at now = our hidden prediction, x predicted change from the visible cameras | hidden-future | alone 0.590 vs ours 0.559; **blend 0.3 -> 0.523, 0.5 -> 0.521** (both days: Fri 0.572->0.527, Sat 0.545->0.519; 11/13 camera-days better; B 0.599->0.547, G 0.742->0.702, D 0.529->0.541) | ➖ public (v30cf, 2026-11-05): 0.719 vs 0.718, no gain on Friday B/G; offline -0.035 not confirmed (33 public windows, within chance spread). Not used for Saturday D anyway |
| G10 | same-week transfer for a hidden camera: its curve on the nearest visible day x (visible cams today / that day) (experiments/exp_same_week_transfer.py) | hidden / hf | alone 0.88-1.64 (often worse than the reference); blends worse on every copy incl. the D rehearsals B/F (hidden 0.668 -> 0.676-0.755) | ❌ day-to-day shape differs too much |
| G11 | public/private split: "approximately 52%" public = Friday's 52.37% of holes exactly | all | CONFIRMED by the host's Evaluation page (2026-11-04 refetch): "The split is by recording: one test recording is on the public board, the other one on the private board. The private board decides the ranking." 52% = Friday -> public Friday 18, final Saturday 19 (final hidden + hf = camera D only) | ✅ decide Saturday choices offline |
| G12 | camera D, each model alone, 4 D-hidden rehearsals (Fri-18 fold, copies B, C, F) | hf / hidden | hf: GBM alone beats v27ms on all 4 (0.528/0.428/0.612/0.597 vs 0.529/0.576/0.644/0.736); hidden: mixed (TabPFN latest better on 2, worse on 2) | ✅ Saturday hf = GBM (v31sat) |
| G13 | Saturday forecast: v10 recipe (fine-tuned Chronos) vs 4-model average, Sat fold + Saturday copies B, D, F | forecast | v10 better on all 4: 0.525/0.571/0.566/0.518 vs 0.631/0.660/0.626/0.617; zero-shot models ~1.0 there. Friday public said +0.020 (1.8 spreads); Jumu'ah windows explain little (18 of 454 windows) | ✅ Saturday forecast = v10 recipe (v31sat), risk noted |
| v31sat | v30cf + Saturday only: forecast = TabPFN-heavy (G15), camera D hf = GBM | final board | built; offline ~ -0.04 on Saturday; public 0.719 = v30cf exactly (2026-11-05), as a Friday-only board predicts. Then v32tabfri put the same forecast recipe on Friday: real-hole forecast 0.760 vs 0.716 | ❌ forecast part withdrawn (offline Saturday tests are not trusted for the forecast slot); replaced by v33sat = v30cf + Saturday D hf = GBM alone only |
| G14 | missing gaps: does the other cameras' movement during the gap predict the gap's level (mean vs linear interpolation)? test-day folds, 177 gaps | missing | corr 0.11 only (our model's own offset: corr 0.53); applying it hurts (0.707 -> 0.75-0.86); even the exact gap level only reaches 0.652 | ❌ missing is near its floor: stop investing |
| G15 | Saturday forecast weights, grid over gbm / fine-tuned Chronos / TabPFN v2 / TabPFN latest on the 4 Saturday tests (Sat fold, copies B, D, F) | forecast | TabPFN-v2-heavy wins: (0, .1, .9, 0) Sat mean 0.513, chosen (.1, .2, .7, 0) 0.516 vs v10's (.1, .5, .4, 0) 0.545 vs 4-model average 0.634; leave-one-test-out picks a TabPFN-heavy set every time (held-out better on 3 of 4) | ✅ v31sat Saturday forecast = .1/.2/.7 (est. -0.007 final vs v10 recipe, -0.03 vs v27ms, on Saturday) |
| G16 | camera D hidden-future specialist: GBM + same-week flag / x3 partner rows / nearby-day D curve features, 4 D rehearsals (experiments/exp_d_specialist_hf.py) | hf (D) | plain GBM 0.589 mean; week 0.584 (better on 2, worse on 2); donor 0.601, all 0.616 (worse) | ❌ keep production GBM alone for Saturday D hf (v31sat) |
| G17 | forecasters by distance of `now` from the nearest prayer (8 copies): fine-tuned Chronos recipe vs 4-model average vs TabPFN-heavy (.1/.2/.7) | forecast | the average is worse in EVERY bin on both day types (e.g. Friday 0-10 min: ft 0.494, avg 0.572, TabPFN-heavy 0.440); TabPFN-heavy best in 7 of 10 bins. Prayer timing does not explain the Friday public preference for the average | ➖ Friday forecast choice stays a public question: v32tabfri built as a one-change Friday probe |
| G18 | camera D HIDDEN specialist: TabPFN v2 / latest / GBM with same-week flag, x3 partner rows, nearby-day D curve + share features, 4 D rehearsals, leave-one-out (experiments/exp_d_specialist.py; spike reproduces production exactly on the copies) | hidden (D) | production (v2 .5 / latest .5) mean 0.604; best recipe 0.595, but chosen-on-3 is worse than production on 3 of 4 held-out rehearsals; TabPFN latest alone 0.607 | ❌ no robust gain: keep production hidden recipe for D |
| G19 | item-3 gate 1: TabPFN forecaster on the 15-min WINDOW LEVEL (one row per window) vs per-minute rows; also level-from-window + shape-from-per-minute; 4 Saturday tests (experiments/exp_window_tabpfn.py) | forecast | window 0.615/0.805/0.650/0.670 vs per-minute 0.545/0.579/0.516/0.542 (Sat19/B/D/F); shaped and 50/50 also worse everywhere | ❌ per-minute rows stay. Side finding: production's 5-bag + smoothed-target TabPFN beats a single fit by 0.04-0.06 -> test more bags / bigger context (G20) |
| G20 | item-3 gate 2: TabPFN v2 forecaster, bags / smoothed target / context size, Sat-19 fold + copy B (experiments/exp_tabpfn_bags.py) | forecast | with a LEVEL target: 1 vs 5 bags 0.545 vs 0.551 (no gain); smoothing none; context 10k -> 20k -> 30k: 0.545 -> 0.541 -> 0.541 (Sat19), 0.579 -> 0.572 (B). Found why production beats this rebuild (0.537 on B): production's target is log1p(y) - lref (the CHANGE vs the last value), not the level | ✅ change target confirmed as the right one; 20k context = small gain, being rechecked with the ratio target |
| G20b | same, with production's ratio target: context 10k vs 20k | forecast | Sat19 0.5431 vs 0.5430; B 0.5246 vs 0.5342 (worse) | ❌ context size is not a lever (10k stays). Note: a single raw-label fit on B (0.525) beat production's bagged smoothed fit (0.537) -> smoothing tested in G21 |
| G21 | item-3 gate 3: TabPFN forecast labels raw vs 3-min smoothed (production), ratio target, 10k, several seeds (experiments/exp_tabpfn_smooth.py) | forecast | B: raw mean-of-3 0.513 vs smooth 0.514; Sat19: raw mean-of-2 0.547 vs smooth 0.549; seed spread 0.03 | ➖ smoothing irrelevant; TabPFN forecaster knobs (target, bags, context, smoothing, window level) are exhausted |


## Appendix C. Experiment source catalog


- [cv_lab.py](<D:/Madinah Ethical AI Competition/experiments/cv_lab.py>) — Cached CV folds for fast model experiments. Folds: hold out each full training day (20260911, 20260912); train on every other released recording (other train days + both test days' released rows), mirroring the submission setup. Datasets are cached to data/cache/folds.pkl.

- [deep_impute_exp.py](<D:/Madinah Ethical AI Competition/experiments/deep_impute_exp.py>) — Deep imputers vs interpolation vs LightGBM on simulated 5-20 min gaps, with an overfitting check. Folds = the two test recordings. For fold r the deep model trains on every other recording; we score held-out : simulated gaps in r (honest) in-sample: simulated gaps in recordings the model trained on (20260911, 20260912, other test day) A large in-sample vs held-out gap = overfitting.

- [exp_change_model.py](<D:/Madinah Ethical AI Competition/experiments/exp_change_model.py>) — SPIKE (throwaway): a model trained directly on "the change over the next 15 minutes", judged on the real test-day folds (validation bank v2 rows of 20260918 / 20260919) against v27ms. Each test day is held out of training (train = every other recording's released rows: train days, short pieces, the other test day). Target per window (recording, camera, now): log mean(next 15 min) - log value at now. Features (all from rows <= now): camera, weekday, time, prayer clock (signed minutes to nearest prayer, which prayer, Jumu'ah), own trend over 3/5/10/15/30 min, own volatility, own level vs today's mean so far, every A-H camera's 5/10-min change (crowd flow), plaza mean change, and the change this camera showed at the same offset around the PREVIOUS prayer today (same-day prayer behaviour). Prediction per minute ahead h: value_now x exp(change x h / 8) ("ramp"; mean over h = 1..15 equals the change), or flat.

- [exp_chronos_hidden.py](<D:/Madinah Ethical AI Competition/experiments/exp_chronos_hidden.py>) — Chronos-2 covariate in-context regression ACROSS DAYS as a hidden-hole expert (modal_app/chronos_hidden.py). For held-out day d and hidden camera c: ONE long context = c on the other days where c is visible (dense train days + other days' released tables, time order, day d never included), each with day d's visible cameras + prayer features (pr_since / pr_until / pr_near) as covariates; the future = day d's visible cameras + prayer features as KNOWN future covariates. Day d's hidden-camera values are never used.

- [exp_crowd_flow.py](<D:/Madinah Ethical AI Competition/experiments/exp_crowd_flow.py>) — SPIKE (throwaway analysis): do cameras lead each other (crowd flow)? All released rows (train days + test days' released rows), past-only quantities at each minute t. src_chg(t) = log level now - log level 10 min ago, for the source camera (3-min past median as level) dst_past(t) = the same for the destination camera dst_fut(t) = log mean(next 15 min) - log value now, for the destination camera (what a forecast must predict)

- [exp_d_specialist.py](<D:/Madinah Ethical AI Competition/experiments/exp_d_specialist.py>) — SPIKE (throwaway): a camera-D specialist for the HIDDEN holes, judged on the 4 rehearsals where D is hidden and the answer is known (Fri-18 fold with D hidden; copies B, F = Saturday 12 Sep with D hidden; copy C = Friday 11 Sep). The final board (Saturday 19) hides D all day, so this is half of the final score's hidden + hidden-future part. Variants of the TabPFN / GBM context (same rows as production, built with the pipeline's own functions): base production features (hidden_feats), all training recordings with D visible week + same_week flag: 1 for rows of the nearest-day recording (the test day's same-week partner) and test rows week3 week + those partner rows repeated 3x donor + "nearby days" features: at the same minute on other recordings within 8 days that have D, the median of log D (smoothed) and of log D - plaza mean (D's share), and how many such recordings all week3 + donor Scored as MAE / host-reference MAE on the bank_v2 rows of each rehearsal (same truth and reference as the baselines). python experiments/exp_d_specialist.py [v2|latest|gbm ...]

- [exp_d_specialist_hf.py](<D:/Madinah Ethical AI Competition/experiments/exp_d_specialist_hf.py>) — SPIKE (throwaway): camera-D specialist for HIDDEN-FUTURE holes (D's next 15 minutes at each `now`), GBM, on the same 4 rehearsals as exp_d_specialist.py. GBM alone is the current winner for D (G12); does adding same-week / nearby-day features help it? All inputs are from rows <= now (the donor features come from other days, never the same day). base production hidden_future_feats week + same_week flag week3 week + same-week partner rows repeated 3x donor + nearby-day D level at the target minute (don_x), its share (don_share), and its change now -> now+h (don_chg), medians over other recordings within 8 days that have D all week3 + donor python experiments/exp_d_specialist_hf.py

- [exp_dayscale.py](<D:/Madinah Ethical AI Competition/experiments/exp_dayscale.py>) — Feature engineering from the EDA (docs/eda.md section 7): the test week is 6-30% busier than the training week, so models that learn a camera's LEVEL from other days under-predict hidden / hidden-future holes. Day-scale features (typical profiles from the TRAINING days of each fold only, never the held-out day): dev_<v> = log level of visible camera v now - its typical log level at this time of day dev_mean = mean over visible cameras (how much busier the plaza is than usual right now) typ_tgt = the hidden camera's typical log level at this time of day hidden: centred 15-min means (whole table allowed) hidden-future: trailing 30-min means up to `now` (no row after now) Also tested: same-week weighting (the other test day x3 in training). GBM (3 LightGBM + CatBoost, as production) on the cv2 TEST-DAY folds, all cameras (primary proxy) and B/G/D. python experiments/exp_dayscale.py

- [exp_denoise.py](<D:/Madinah Ethical AI Competition/experiments/exp_denoise.py>) — Train on denoised labels (centred rolling median of the true counts), score on raw labels. Test-day folds.

- [exp_dfm_probe.py](<D:/Madinah Ethical AI Competition/experiments/exp_dfm_probe.py>) — Dynamic factor model + Kalman smoother as a gap filler (feasibility on test-day simulated gaps).

- [exp_dual.py](<D:/Madinah Ethical AI Competition/experiments/exp_dual.py>) — Second opinion for v12's non-forecast changes on the cv2 TEST-DAY folds (the test days' own released rows), because the replica alone mis-ranked the forecast change (v12 public 0.745 vs v10 0.728). hidden-future: GBM with / without test-shaped (masked) rows; v10 blend (1/3 each) vs v12 blend (gbm .9 + latest .1) hidden : GBM with / without masked rows; v10 blend (TabPFN v2/latest .5/.5) vs v12 (latest .8, v2 .1, gbm .1)

- [exp_dual_missing.py](<D:/Madinah Ethical AI Competition/experiments/exp_dual_missing.py>) — Second opinion for the Chronos-2 two-way gap fill on the cv2-style TEST-DAY missing folds (40 simulated gaps blanked on each test day's released table, 4 rounds per day; frames from experiments/exp_missing_v2.py). python experiments/exp_dual_missing.py

- [exp_error_budget.py](<D:/Madinah Ethical AI Competition/experiments/exp_error_budget.py>) — Error budget on the real test-day folds (validation bank v2 rows of 20260918 / 20260919), current best recipe v27ms. For each hole kind, three "if we knew X" scores (MAE / host-reference MAE, lower is better): ours v27ms as submitted level fixed ours, but every hole group shifted so its mean error is zero (group = one forecast window, one hidden camera-day, one missing gap): what is left once the LEVEL is right (only shape + noise remain) noise floor predicting the true 9-minute centred median of the released series: the minute-to-minute scatter no model can predict (a lower bound for any method) Headroom = (ours - noise floor) / 4 points of the final score per kind (each kind is 25% of the score).

- [exp_forecast_new.py](<D:/Madinah Ethical AI Competition/experiments/exp_forecast_new.py>) — Forecast: (a) same-day online bias correction from errors already observable at `now`; (b) prayer-phase analog forecaster (Periodic-CRN idea). Test-day folds.

- [exp_gate_v3.py](<D:/Madinah Ethical AI Competition/experiments/exp_gate_v3.py>) — Gate v3: simple robust experts + horizon bins for forecast / hidden-future / hidden, and a per-kind scale check. The noise-aware missing gate gained because plain interpolation joined the experts. Same idea here: forecast experts + last value (ref), mean of the last 3 / 5 / 10 released minutes (all at or before `now`) forecast bins camera group x level (gate v2) vs x horizon (1-5 / 6-10 / 11-15) hidden-future v19 fixed 1/3 mix vs LODO gates (global / horizon bins), with and without the reference hidden v19 fixed .5/.5 vs LODO global / level-binned gates, with and without the reference scale one multiplicative factor per kind fit on 3 days, applied to v19 on the 4th Everything leave-one-day-out on the 4-day bank; adopt only if better pooled AND on >= 3 of 4 days. python experiments/exp_gate_v3.py

- [exp_hf_stack.py](<D:/Madinah Ethical AI Competition/experiments/exp_hf_stack.py>) — Hidden-future using out-of-fold causal hidden estimates as features (lit: forecast from the T2 estimate history).

- [exp_hf_via_forecast.py](<D:/Madinah Ethical AI Competition/experiments/exp_hf_via_forecast.py>) — Hidden-future = hidden-camera mapping applied to FORECASTED visible cameras at now+h. Only rows <= now are used (forecasts are made at now). Test-day folds.

- [exp_hidden.py](<D:/Madinah Ethical AI Competition/experiments/exp_hidden.py>) — Hidden-camera feature experiments on the 8-fold cv2 setup (pooled ratios, test-day folds = honest).

- [exp_hidden2.py](<D:/Madinah Ethical AI Competition/experiments/exp_hidden2.py>) — Hidden-camera: camera-agnostic plaza-state features (PCA / shares / ranks), Traffic4cast-style. Pooled ratios over the 8-fold cv2 setup; test-day folds are the honest proxy.

- [exp_hidden_expert_v19.py](<D:/Madinah Ethical AI Competition/experiments/exp_hidden_expert_v19.py>) — Cross-day Chronos-2 hidden expert (full-day fine-tune, seeds hidf1 / hidf1s1 / hidf1s2) on top of v19's hidden mix. v19 hidden = 0.5 TabPFN v2 + 0.5 TabPFN latest (v10 weights). In the real test the hidden holes are ONLY cameras B, G (Fri 09-18) and D (Sat 09-19), so the evaluation uses the bank's B/G/D hidden rows on all 4 held-out days (replica 0911 B+G, 0912 D; test-day folds 0918 D, 0919 B+G). The mixing weight w is fit on 3 days and scored on the 4th; fixed w are shown too. Adopt if better pooled AND on >= 3 of 4 days. python experiments/exp_hidden_expert_v19.py (writes data/cache/chronos_hidden_ens_test.csv if it passes)

- [exp_level_jitter.py](<D:/Madinah Ethical AI Competition/experiments/exp_level_jitter.py>) — SPIKE (throwaway): LEVEL-JITTER augmentation for the hidden model (G26). The hidden camera's day level is unobservable on the test day (Friday B/G). Teach the model that explicitly: each training day's target rows are duplicated K times with the target multiplied by exp(N(0, sigma)) (a synthetic day-level shift), so the context carries "the same visible cameras can go with a higher or lower level", and the MAE-optimal (median) answer hedges across levels. Compared with prod (no jitter) on rehearsals A, E (Fri B/G), D (Sat B/G), Sat19. python experiments/exp_level_jitter.py [v2|latest] [A E D Sat19]

- [exp_level_oracles.py](<D:/Madinah Ethical AI Competition/experiments/exp_level_oracles.py>) — SPIKE (throwaway analysis): where does the forecast error come from? Real test-day folds, forecast holes. Each forecast window (day, now, camera) is predicted flat at one level. Scores = MAE / host-reference MAE. ref last released value <= 5 min before now (the host reference, = 1.0) med5 median of the last 5 released minutes (a less noisy "current level", past only) oracle_now the TRUE smooth level at now (centred 9-min median, uses the future: an oracle), no change oracle_change med5 x the TRUE change over the window (oracle on the change, past-only current level) template med5 x typical change at this point of the prayer clock, learned from other days (past only) template_cam same, per camera when it has enough history ours v27ms as submitted python experiments/exp_level_oracles.py

- [exp_llm_fm.py](<D:/Madinah Ethical AI Competition/experiments/exp_llm_fm.py>) — Analog-conditioned foundation model, scored on the test-day validation bank. For each forecast origin the last 12 minutes are matched to past windows from other days (same shape, same prayer phase). A chat model on OpenRouter then returns the next 15 minutes as multipliers of the last count. A scaled average of the retrieved windows is scored beside it, with no API call.

- [exp_masked_tab_fc.py](<D:/Madinah Ethical AI Competition/experiments/exp_masked_tab_fc.py>) — TabPFN forecaster with test-shaped context rows, checked on the cv2 TEST-DAY folds (the replica already showed 0.509 -> 0.489). Same 5 context bags as exp_push (10k rows each), but the pool also holds dense days re-masked with random 30-min blank schedules (train.build_forecast_masked, K=20). python experiments/exp_masked_tab_fc.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/masked_fc_payload.pkl --out data/cache/masked_fc_v2.pkl --version v2 python experiments/exp_masked_tab_fc.py eval

- [exp_missing_dfm.py](<D:/Madinah Ethical AI Competition/experiments/exp_missing_dfm.py>) — Missing gaps: does the dynamic-factor-model (Kalman smoother) signal help the GBM gap model? Same realistic protocol as exp_missing_v2.py, smaller: 2 eval rounds x ~40 gaps, same-day 6x300, others 3 rounds.

- [exp_missing_lr.py](<D:/Madinah Ethical AI Competition/experiments/exp_missing_lr.py>) — Missing gaps: does low-rank completion help? 8-fold cv2, test-day folds = honest proxy.

- [exp_missing_noise.py](<D:/Madinah Ethical AI Competition/experiments/exp_missing_noise.py>) — Noise-aware gate for missing gaps (docs/data_explained.md idea 5). Minute jitter is ~3% on busy cameras and ~14% on quiet ones; on a jumpy camera the models may chase noise and plain interpolation (the host reference) may be the better anchor. Gate the missing blend by how noisy the camera is THAT DAY, measured from its released rows (known at test time; missing holes may use the whole released table), and let interpolation ('ref') be one of the experts.

- [exp_missing_tabpfn.py](<D:/Madinah Ethical AI Competition/experiments/exp_missing_tabpfn.py>) — Missing gaps: TabPFN with same-day context (in-context learning on the test day's own simulated gaps). Needs data/cache/ms_v2_frames.pkl + ms_v2_others.pkl from experiments/exp_missing_v2.py. python experiments/exp_missing_tabpfn.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_ms_payload.pkl --out data/cache/tabpfn_ms_pred_<v>.pkl --version <v> python experiments/exp_missing_tabpfn.py eval

- [exp_missing_v2.py](<D:/Madinah Ethical AI Competition/experiments/exp_missing_v2.py>) — Missing gaps v2: same-day correlation-weighted deviation features, evaluated in the realistic setup (~40 eval gaps/round blanked first, same-day 12x300 simulated gaps x3 weight, no shrink, test-day folds). Saves every frame to data/cache/ms_v2_frames.pkl for the TabPFN run (experiments/exp_missing_tabpfn.py).

- [exp_models.py](<D:/Madinah Ethical AI Competition/experiments/exp_models.py>) — Compare model families / blends on cached CV folds.

- [exp_partner_hidden.py](<D:/Madinah Ethical AI Competition/experiments/exp_partner_hidden.py>) — SPIKE: SAME-WEEK PARTNER hidden context (G27). Friday 18 Sep's hidden B/G may follow Saturday 19 Sep's own B/G relation (the nearest other day where B/G are visible) better than the all-days pool. prod production context (all days) partner partner day's rows only up3 all days + partner rows x3 mix50 0.5 prod + 0.5 partner (log space) python experiments/exp_partner_hidden.py [v2|latest] [A E D Sat19]

- [exp_perday_median.py](<D:/Madinah Ethical AI Competition/experiments/exp_perday_median.py>) — SPIKE (throwaway): PER-DAY hidden models + cross-day MEDIAN (G25). Friday hidden B/G: the test day's level of the hidden camera is unobservable (no released B/G rows on 09-18), and the B-vs-others relation shifts from day to day (same-day fit 0.55 vs other-day transfer 0.87). Production pools all days into one context and effectively predicts a mean relation. Here each training day gets its OWN TabPFN context (that day's rows only, production features), the test day is predicted once per day, and the per-minute MEDIAN across days is the MAE-optimal answer under "we do not know which day's relation holds today". Variants (per target camera, score = MAE / reference MAE on bank_v2 truth rows): prod production context (all days pooled) pd_med median over days of the per-day predictions pd_mean mean (log space) pd_trim 20% trimmed mean mix50 0.5 prod + 0.5 pd_med fri_med median over Friday days only (Friday rehearsals) python experiments/exp_perday_median.py [v2|latest] [A E D Sat19]

- [exp_pooled_hidden.py](<D:/Madinah Ethical AI Competition/experiments/exp_pooled_hidden.py>) — SPIKE (throwaway): POOLED hidden model = one TabPFN context for "predict camera X from the others", for every camera X, INCLUDING the test day's own visible cameras as labelled rows. Production trains one model per target camera on other days only, so it never sees the test day's regime (Friday B/G: public 0.81, rehearsal 0.871 vs Saturday 0.598). Feature template is fixed over ALL_CAMS (a target's own columns are NaN) + the target's integer id + one-hot. prod production: per-target context, hidden_feats(visible), other days only (reproduces the bank baseline) pool random 10k rows from all (day, target) pairs incl. the test day's visible cameras pool_tgt all rows of the target camera (other days) + all test-day rows + random others up to 10k pool_td test-day rows repeated 2x + all target rows + random others up to 10k Rehearsals (bank_v2 truth + host reference): A, E = Friday 11 Sep with B/G hidden; D = Saturday 12 Sep with B/G hidden; Sat19 = real Saturday fold with B/G hidden. Go = Friday B/G improves by >= 0.04 without hurting Saturday. python experiments/exp_pooled_hidden.py [v2|latest] [A E D Sat19]

- [exp_push.py](<D:/Madinah Ethical AI Competition/experiments/exp_push.py>) — Push lower: (a) TabPFN bagging over context samples (forecast, hidden-future), (b) larger context for the newest TabPFN (forecast), (c) longer leads/lags + 30-min smoothing for hidden TabPFN. Test-day folds. python experiments/exp_push.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/push_bag.pkl --out data/cache/push_bag_<v>.pkl --version <v> (v2, latest) modal run modal_app/tabpfn_hidden.py --payload data/cache/push_big.pkl --out data/cache/push_big_latest.pkl --version latest python experiments/exp_push.py eval

- [exp_same_week_transfer.py](<D:/Madinah Ethical AI Competition/experiments/exp_same_week_transfer.py>) — SPIKE (throwaway): "same-week transfer" for a hidden camera. Take the camera's real curve from a nearby day where it is visible (the donor day), scale it by how much busier today is than the donor day on the cameras visible on both. hidden pred(t) = donor_c(t) x ratio(t), ratio = visible cams today / donor day, centred 31-min means hidden-future pred(n+h) = donor_c(n+h) x ratio(n), ratio from the last 30 min up to now only (rule: no row after now; the donor day is an earlier or other recording) Judged where the answer is known: copies B, F Saturday 12 Sep with D hidden, donor = Friday 11 Sep (the day before) <- rehearsal of the final board (final board: Saturday 19 Sep, D hidden, donor Friday 18 Sep) copy C Friday 11 Sep with D hidden, donor = Saturday 12 Sep (the day after) test-day folds each camera hidden in turn on 18 / 19 Sep, donor = the other test day (where that camera is visible) Compared with v27ms's hidden / hidden-future recipe on the same rows, alone and blended. python experiments/exp_same_week_transfer.py

- [exp_sameday_amount.py](<D:/Madinah Ethical AI Competition/experiments/exp_sameday_amount.py>) — Missing gaps: how much same-day simulated data? (x3 weight, no shrink; test-day folds, ~40 eval gaps/round).

- [exp_sameday_fc.py](<D:/Madinah Ethical AI Competition/experiments/exp_sameday_fc.py>) — Same-day context for the TabPFN forecaster: does adding the held-out day's own earlier released minutes to the test-shaped 10k context (exp_masked_tab_fc) lower forecast error? For each bank day d and each forecast `now` t of d: context = 10k rows sampled from the masked pool of the OTHER days (as exp_masked_tab_fc, bag b -> random_state 100+b) + same-day rows: forecast_rows on d's released table at pseudo-nows t' with every target t'+h <= t (identical to building on the table with all rows > t blanked: features only look back), up to N_SAME rows sampled with recency weight exp(-(t - t')/TAU), duplicated x1 or x3 Xte = the bank rows of (d, t), FC_FEATS rebuilt with forecast_rows on d's released table truncated at t Arms: ctrl (pool only, same bags: isolates the same-day effect), x1, x3. Replica days use the replica's released table and a plaza profile without the held-out day (as the replica pipeline); test-day folds the train-day profile.

- [exp_sameweek_tabpfn.py](<D:/Madinah Ethical AI Competition/experiments/exp_sameweek_tabpfn.py>) — Same-week signal for the hidden camera in TabPFN (test-day folds, every hidden scenario). The test week is 6-30% busier than the training week, and in each test-day fold the OTHER test day is from the same week. Variants of TabPFN v2's context (local GPU), all scored as MAE / host-reference MAE: base : as production (training-week days + other test day, log1p target) dup3 : the other test day's rows repeated 3x in the context week : extra feature "same_week" (1 = test-week row, 0 = training week); held-out rows get 1 week3 : both python experiments/exp_sameweek_tabpfn.py [hidden|hf]

- [exp_smooth_tab.py](<D:/Madinah Ethical AI Competition/experiments/exp_smooth_tab.py>) — TabPFN trained on 3-min rolling-median labels vs raw labels (same contexts/features as the raw runs). Test-day folds; scored on raw labels. python experiments/exp_smooth_tab.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/smooth_tab.pkl --out data/cache/smooth_tab_<v>.pkl --version <v> python experiments/exp_smooth_tab.py eval

- [exp_tab_seeds.py](<D:/Madinah Ethical AI Competition/experiments/exp_tab_seeds.py>) — TabPFN seed ensembles (random_state 0/1/2) and more estimators for HIDDEN holes, on both checks: test-day folds (payload of exp_tabpfn_fc_hidIM, cameras A-M) and the replica runs r11@A/B. python experiments/exp_tab_seeds.py build -> data/cache/seeds_{td,rep}_payload.pkl (modal runs, see main) python experiments/exp_tab_seeds.py eval

- [exp_tabpfn_bags.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_bags.py>) — SPIKE (throwaway), item-3 gate 2: does the TabPFN v2 forecaster improve with more bags (random 10k-row contexts averaged) or a bigger context? Production: 5 bags x 10,000 rows, 3-min smoothed target. Judged on Sat-19 fold + copy B (rows from exp_window_tabpfn.build). Predictions are averaged in log space. python experiments/exp_tabpfn_bags.py

- [exp_tabpfn_compare.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_compare.py>) — TabPFN v2 vs latest (Prior Labs licensed) vs GBM, all three hole kinds, test-day folds, fixed reference.

- [exp_tabpfn_fc_hidIM.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_fc_hidIM.py>) — B: TabPFN as a third forecaster (with GBM + 4-seed Chronos). C: TabPFN hidden with cameras I-M as inputs. Test-day folds. python experiments/exp_tabpfn_fc_hidIM.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_fcim_payload.pkl --out data/cache/tabpfn_fcim_pred_<v>.pkl --version <v> python experiments/exp_tabpfn_fc_hidIM.py eval

- [exp_tabpfn_hidden.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_hidden.py>) — TabPFN vs our GBM ensemble for the hidden camera, on the test-day folds (every hidden scenario). python experiments/exp_tabpfn_hidden.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_hidden_payload.pkl --out data/cache/tabpfn_hidden_pred.pkl python experiments/exp_tabpfn_hidden.py eval

- [exp_tabpfn_more.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_more.py>) — TabPFN v2 vs our GBM ensemble for hidden-future and missing gaps (test-day folds). python experiments/exp_tabpfn_more.py build modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_more_payload.pkl --out data/cache/tabpfn_more_pred.pkl python experiments/exp_tabpfn_more.py eval

- [exp_tabpfn_smooth.py](<D:/Madinah Ethical AI Competition/experiments/exp_tabpfn_smooth.py>) — SPIKE (throwaway), item-3 gate 3: production smooths the TabPFN forecast labels (3-min window). Raw vs smoothed labels, ratio target (production's), 10k context, several seeds, on copy B and the Sat-19 fold. python experiments/exp_tabpfn_smooth.py

- [exp_transductive_missing.py](<D:/Madinah Ethical AI Competition/experiments/exp_transductive_missing.py>) — Same-day (transductive) training for missing gaps. Rules: missing holes may use the whole released table, and models may be trained on any released row. Eval gaps are blanked first, so their truth never reaches training.

- [exp_transductive_missing_tune.py](<D:/Madinah Ethical AI Competition/experiments/exp_transductive_missing_tune.py>) — Same-day (transductive) training for missing gaps. Rules: missing holes may use the whole released table, and models may be trained on any released row. Eval gaps are blanked first, so their truth never reaches training.

- [exp_week_calib.py](<D:/Madinah Ethical AI Competition/experiments/exp_week_calib.py>) — Week calibration for hidden / hidden-future (docs/data_explained.md idea 1). The test week is 6-30% busier than the training week, by camera, so the hidden models (which learn a camera's level from both weeks) are biased per camera. In the real test the hidden place is VISIBLE on the other day of the same week (B, G hidden Fri 09-18 but released Sat 09-19; D hidden Sat but released Fri), and the bank already holds an out-of-sample prediction of that camera on that other day (cv2 folds: 09-19 hides B+G together, 09-18 hides D alone, exactly the real visible sets). So: measure the camera's bias on the other same-week day, apply it here.

- [exp_weekday_d.py](<D:/Madinah Ethical AI Competition/experiments/exp_weekday_d.py>) — SPIKE: SAME-WEEKDAY up-weighting for camera D hidden (G28, follows G27). Saturday 19 Sep's camera D is the private board's hidden camera. Context = all days + same-weekday days x2 or x3 extra, vs production. Rehearsals: B, F = Sat 09-12 with D hidden (the ones that matter), C = Fri 09-11, Fri18 = real Friday fold. python experiments/exp_weekday_d.py [v2|latest]

- [exp_weights.py](<D:/Madinah Ethical AI Competition/experiments/exp_weights.py>) — Metric-aligned training: the score is raw-count MAE, so weight log-space L1 rows by count level.

- [exp_window_tabpfn.py](<D:/Madinah Ethical AI Competition/experiments/exp_window_tabpfn.py>) — SPIKE (throwaway), item-3 gate 1: a TabPFN forecaster trained on the WINDOW LEVEL (log of the mean of the next 15 minutes, one row per (recording, now, camera)) instead of 15 per-minute rows. The error budget says the 15-minute level is nearly all of the forecast error (G1-G3). Judged on the 4 Saturday tests (Sat-19 fold, copies B, D, F) and the Fri-18 fold, against the per-minute TabPFN built the same way here (production-like: FC_FEATS, 10k context) and the bank's production columns. per_min TabPFN v2 on per-minute rows (log1p y), predict each minute (production-like) window TabPFN v2 on one row per window (log1p mean y), predict a flat level shaped per_min shifted so its window mean (in log) equals the window model's (level from window, shape from per_min) Context: every other recording's windows (never the test recording), rows <= now only. python experiments/exp_window_tabpfn.py

- [local_gpu_bench.py](<D:/Madinah Ethical AI Competition/experiments/local_gpu_bench.py>) — Benchmark TabPFN on the local GPU with real payload cases (hidden ~2k ctx, forecast 10k ctx, forecast 30k ctx).

## Related benchmark research

The companion [IEEE TrafficFlowBench research kit](../research/IEEE-TrafficFlowBench/README.md) contains the verified comparison with freeway reconstruction and queue forecasting, an organizer source clone, participant methods, public notebook inventory and related papers. The strongest transferable ideas are controlled masks, fixed eligibility, temporal holdouts and explicit inference cutoffs. TrafficFlowBench road physics requires topology and physical variables that Madinah does not release.

## Late update. Forecast origin comparison

The workspace gained [exp_fc_origin_gap.py](<D:/Madinah Ethical AI Competition/experiments/exp_fc_origin_gap.py>) while this handbook was being prepared. Its [origin features](<D:/Madinah Ethical AI Competition/logs/fc_origin_gap.csv>) and [recipe scores](<D:/Madinah Ethical AI Competition/logs/fc_origin_recipes.csv>) provide a first result for the forecast investigation. Restricting the bank to origins with last observation age zero and at least 12 observations in the preceding 30 minutes retained 6,479 of 13,472 rows.

| Forecast recipe | All origins | Restricted origins | Actual public Friday |
|---|---:|---:|---:|
| v22fm | .633 | .687 | .716 |
| v10 | .548 | .641 | .736 |
| TabPFN-heavy | .526 | .605 | .760 |
| v23c | .687 | .734 | .764 |

The restricted slice narrows the v22fm versus v10 gap but still ranks the three main recipes in the opposite order to the public board. The remaining investigation should compare source recordings, camera groups, crowd changes, event phase and horizons on common eligible rows. Treat the restricted slice as a diagnostic and keep the verified forecast mixture as the baseline.
