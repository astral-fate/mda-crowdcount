# Competition evidence audit — 7 November 2026

## Decision

The live Kaggle API confirms **0.715, rank 18**, versus **0.629 first** and **0.682 second**. The latest scored submission is v36shr. v38gpool and the four single-forecaster probes are not in the returned submission history. No submission was made during this audit.

There is no evidence-backed recipe in the workspace that can currently be promised to beat 0.629. The gap is 0.086 overall, or 0.344 summed across four equally weighted kinds. That is a substantial modeling gap, not something the existing shrinkage candidates close. The leader's method and per-kind scores are unknown.

The best next investment is a small, controlled investigation of **forecast validation mismatch and hidden-camera transfer**, with a separate Saturday decision. Preserve v36shr and the Saturday hedge v37sat as baselines. Do not spend all five slots automatically on the prepared batch.

## Scope and reproducible outputs

Read the main evidence documents, recorded session, experiment descriptions, selected implementations and results; scanned and hashed 436 files across docs, logs, experiments, scripts, src, configs, tests, modal_app, progress and submissions. Text scan covers 197 files. Validated all 62 submission CSVs. Inspected the 28,733-row bank, model coverage, recipe scores and selected submission differences. This is an evidence audit, not a line-by-line proof of every script or a retraining of every checkpoint. Model binaries and virtual environments were not exhaustively inspected.

Run `python scripts/audit_evidence.py` to reproduce the local audit. Outputs in `docs/audit_20261107/`:

- `file_inventory.csv`: file sizes and SHA-256 hashes.
- `text_scan.json`: text-file coverage, failure markers and log endings.
- `submission_checks.csv`: schema, IDs, finiteness and nonnegativity.
- `submission_deltas.csv`: actual changed rows by recording, kind and camera.
- `bank_coverage.csv`, `recipe_scores.csv`, `summary.json`: model coverage and rescoring evidence.

Verification: 13 existing tests passed across `test_score_replica.py`, `test_backtest.py`, `test_hidden_override.py` and `test_chronos_paths.py`. These existing tests do not cover the missing-prediction defect demonstrated by the audit. No production model code, configs or submission CSVs were modified. The backtest test regenerates its existing `logs/backtest_*.csv` reports.

Live source: https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/leaderboard ; authenticated Kaggle CLI leaderboard and submission history retrieved during this audit. Local rule snapshot: `docs/competition_pages_20261104.json`. The public webpage confirms an approximately 52% public / 48% private split. Recording-specific interpretation is supported by the saved Evaluation text and the unchanged public score after Saturday-only changes. Rule details and deadline were not independently refreshed in this audit.

## What actually earned the gains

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

## Findings that change our decisions

### 1. Some earlier strategic conclusions are unsupported

`docs/leaderboard_story.md` infers the leader must have fixed Friday hidden B/G and likely used leaderboard probing. Neither follows from an aggregate score. Several kinds could improve jointly, or forecast could improve beyond our tested methods. There is no evidence to attribute the leader's result to probing or to predict that they will fall on the private board.

`experiments/exp_error_budget.py` calls a centered nine-minute median of observed labels a noise floor. This is a useful smoothing diagnostic that uses otherwise unavailable values; it is not an irreducible-error bound. Predictable high-frequency movement can beat a smoother, and unknown label noise is not measured by smoothing alone. The own-window median residual correction is likewise an oracle diagnostic, not an achievable gain forecast. The script's docstring says mean correction but its implementation uses a median.

The differing missing-task numbers in the narrative (roughly .58, .486 and .652) arise from different diagnostics/subsets. They do not justify declaring missing solved. Prioritize it below larger structural uncertainties, but do not assert there is zero remaining room.

### 2. A confirmed scorer defect, but not the explanation for the saved recipe reversal

In `scripts/backtest_validation.py::copy_scores`, pandas sums skip missing prediction errors while retaining their reference errors. A two-row example scoring 1.0 becomes 0.5 when one prediction is NaN, and 0.0 when both are NaN. Future candidate scoring must fail on missing predictions for eligible truth/reference rows. Fix the evaluation cohort first, then score every candidate on exactly that cohort.

I checked all nine saved recipes: **zero missing predictions on labeled rows**. The forecast components of the four-model recipe also have full coverage on labeled forecast rows across every copy. Therefore this defect does not explain the historical forecast ranking reversal. Missing truths occur in several replica groups; report them explicitly rather than treating every bank row as a scored observation.

`scripts/score_replica.py::score` instead filters missing predictions, which allows different models to be scored on different row sets. Both scorers need explicit coverage checks. Production `stage_blend` also silently renormalizes available model weights and can fill absent outputs with the reference. This is a useful fallback but changes the recipe; require complete expected columns when comparing models.

### 3. More masks are not more independent days

A/C/E all come from 11 September; B/D/F all come from 12 September. B and F are therefore one source-day observation under two masks, not two independent Saturday successes. The main backtest correctly aggregates copies by source day, but several experiment summaries emphasize counts of rehearsals. Hyperparameter choices and uncertainty estimates must leave entire source days out, including all masks. Forecast windows overlap too, so row-wise uncertainty would be too optimistic.

The older `src/cv2.py` explicitly builds one plaza profile from all training recordings before holding out train-recording folds. That includes held-out training-day information. It does not establish leakage in real test-day folds or every newer replica, but blanket statements that all validation is leak-free are too broad. Audit preprocessing per evaluation path.

### 4. Config names do not fully describe submitted recipes

Custom builders directly patch submission CSVs. For example, v37sat's YAML has generic hidden-future weights of approximately one-third each, while its CSV changes Saturday D hidden-future to GBM alone. The generic pipeline has no recording-specific override implementing that change. The four-model forecast slot also depends on prepared cached prediction files; the YAML's Chronos paths alone describe fine-tuned Chronos.

Do not run `run.py all --config configs/v37sat.yaml` assuming it reconstructs the existing final candidate. Add a build manifest with parent CSV hashes, prediction hashes, model versions, seed list, exact builder command and overrides. Rebuild to a new output and verify equality before replacing any candidate.

Actual CSV checks confirm:

- v36shr vs v27ms changes Friday hidden B/G and hidden-future B/G only.
- v37sat vs v36shr changes **162 Saturday D hidden-future rows only**.
- v38gpool vs v36shr changes **280 Friday hidden G rows only**, mean absolute change about **0.578 people**. It cannot improve Saturday as currently built.
- v35lk changes the intended 89 missing rows, but scored **0.804**. Retire both leak variants from final consideration.
- All four prepared forecast probes change Friday forecast rows only.

### 5. A newer Saturday result exists, but is not ready to promote

`logs/weekday_d_v2.csv` shows same-weekday x3 context improves D hidden from **.7201 to .6696** on B and **.7157 to .6911** on F. Their average change is approximately **-.0376 in the hidden kind**. If that improvement held for the deployed model and target day, the mechanical overall effect would be about -.0094. This is not a private-score prediction.

Both masks use the same Saturday source. The Friday controls worsen under x3 (C .5698 to .5905; Fri18 .5447 to .5889). The latest-model log contains only startup output, with no completed result CSV visible. The deployed hidden baseline averages v2 and latest, so single-model gains cannot be directly assigned to that ensemble. Complete matched-baseline, multi-seed, ensemble-level evaluation before using this lead. The main ablation log has not incorporated these results.

### 6. Forecast validation still samples a different problem

The archived validation comparison gets 4/5 large public changes right; increasing masks does not improve that. All checks prefer v10 to the four-model mixture, whereas public prefers the mixture. This establishes a domain mismatch, not that offline validation is universally useless.

The raw files and saved page disagree on row counts. The assertion that exactly 645 submitted rows are unscored is a hypothesis; stale documentation is another explanation. Do not delete or deprioritize rows on this basis.

## Prioritized work plan

| Priority | Work | Required evidence before promotion |
|---|---|---|
| 0 | Strict scoring coverage; immutable submission manifests; reconcile raw experiment outputs with the summary | Current baseline reproducible, no silent recipe changes, same evaluation rows |
| 1 | Diagnose forecast mismatch using cached tasks and predictions | Compare real forecast origins vs validation origins: preceding blank duration, age of last observation, missingness, camera availability, level/trend and prayer phase; quantify support overlap and score matched slices without tuning to public labels |
| 2 | Finish same-weekday D hidden experiment | Both TabPFN versions, matched seeds and deployed .5/.5 ensemble; report source-day results, separate Saturday evidence from Friday controls; reserve as a hedge if evidence remains one Saturday |
| 3 | New hidden-camera transfer test: align recordings by visible-camera event progression | Infer rise/peak/decay timing from visible cameras only; use aligned donor features alongside production features; test B/G and D with whole source days held out |
| 4 | Targeted forecast model test after mismatch analysis | One change addressing the measured mismatch, evaluated at test-like origins with causal inputs; compare to v36shr forecast, not an obsolete single-model baseline |

Priority 3 differs from the failed fixed-clock donor copy, global day-scale correction and generic prayer-time features: the hypothesis is that the same prayer clock can correspond to different actual crowd-flow phases. The existing logs show lead/lag signal and within-day hidden shape errors, but do **not** prove that adaptive alignment will improve prediction. Treat it as a falsifiable experiment, with a small fixed set of alignments learned from training days. For forecast/hidden-future, phase estimation must stop at `now`; full-day alignment is only appropriate for hidden/missing tasks under the recorded input rules.

Metric-aligned weighting has already been tried (`experiments/exp_weights.py`), so it is not an untouched new idea. TabPFN inference already requests the median; merely changing mean to median is also not new. Avoid presenting these as unexplored breakthroughs.

## Submission policy for the next round

Do not run `scripts/submit_1107.ps1` automatically: it consumes all five slots on v38gpool plus four diagnostic probes, regardless of intermediate scores. There is no new scored result from that batch in the API history retrieved here.

If seeking a modest immediate public gain, v38gpool is the available isolated candidate, but its benefit is unverified and Friday-only. It is not a path to closing .086 by itself. Keep Saturday's candidate separate.

For forecast diagnosis, choose a single family probe only when its answer will change the next experiment; inspect the result before choosing another. Four scalar single-model MAEs cannot determine optimal blend weights because they do not reveal joint residual signs. Prefer a concrete candidate addressing the measured mismatch over a full diagnostic batch. Reserve at least two daily slots for follow-ups.

Record public changes as paired evidence on one fixed recording. A .001 change is a real displayed-score difference, not automatically random leaderboard noise; uncertainty concerns transfer to other recordings and rounding. v10 vs v11 is not a repeated identical run because the recipe changed.

For final selection, v36shr is the public-confirmed baseline and v37sat is a plausible Saturday D hidden-future hedge. Neither has an observed private score. Keep the Saturday forecast mixture conservative until new evidence warrants changing it. The strongest route to first is a transferable structural gain, and the current evidence does not yet establish one.
