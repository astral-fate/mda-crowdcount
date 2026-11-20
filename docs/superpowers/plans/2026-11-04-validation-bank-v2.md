# Validation Bank v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build more masked replica copies of the training days, score the 9 rebuildable public recipes on them plus the test-day folds, and report whether the new check agrees with the leaderboard better than the 4-day bank.

**Architecture:** Generalise the two hard-coded replicas (`scripts/make_replica.py`, A/B) into a layout table. Each layout gets its own raw folder and runs the existing pipeline stages (GBM/TabPFN via `run.py`, fine-tuned Chronos via `scripts/replica_chronos.py`, zero-shot FMs via `scripts/fm_forecast.py`, Chronos gap filler via `scripts/chronos_imputer.py`). A new stacker writes `data/cache/bank_v2.pkl`, and a backtest script scores the public recipes on the old and new banks side by side.

**Tech Stack:** Python 3.14 main env (pandas, numpy, LightGBM, TabPFN, chronos), `.venv_fm` (Python 3.11: TimesFM, Moirai), `.venv_toto`, pytest 9.0.3, local RTX 2060.

**Spec:** `docs/superpowers/specs/2026-11-04-validation-bank-v2-design.md`

## Global Constraints

- One heavy GPU job at a time, on the local GPU (`MDA_GPU=local`). No Modal.
- No Kaggle submissions in this project.
- Never print or write secrets from `.env`.
- The replica's source recording must never appear in that replica's training data (train.csv, Chronos fine-tune set, FM history after `now`).
- Existing replicas A and B and `data/cache/bank.pkl` must stay byte-identical (the old check is the bar to beat).
- Reports go to `docs/*.md` (no Artifacts). Plain language and numbers, for a reader who is not a time-series expert.
- Pass bar (verbatim from the spec): the 6 pairs v10→v21zs +.006, v10→v21hx +.013, v10→v22fm −.005, v22fm→v23a +.007, v22fm→v23c +.012 and v22fm→v27ms −.005 all get the right direction, and Spearman ≥ 0.7 against public over the 9 recipes.
- The project is not a git repo, so the "commit" steps become "note the result in `docs/ablation_log.md` when the task produces a number".

## Review Focus

1. **Short pieces with too few minutes for a 30-min blank plus a 15-min forecast near the edge.** Expect those nows to be skipped, not crashed or truncated. Test: `test_short_piece_nows_fit` (Task 2).
2. **Shifted nows landing past the day's last minute.** Expect them to be dropped. Test: `test_shift_drops_out_of_range` (Task 2).
3. **A hidden camera in the layout that the source day never recorded** (cameras I-M exist only on test days). Expect it to be skipped with a printed note. Test: `test_hidden_absent_camera_skipped` (Task 2).
4. **A recipe column missing on some days** (for example TiRex not run on short pieces). Expect the weights to renormalise over the columns present, as in production `blend`, and the run to report which days lacked the column. Test: `test_recipe_renormalises_missing_column` (Task 5).
5. **The same source day counted several times so it outweighs the test-day folds.** Expect a pooled score that weights each source day equally (copies averaged first). Test: `test_pooled_weights_source_days_equally` (Task 5).

---

### Task 1: Test scaffold + layout table

**Files:**
- Create: `tests/conftest.py`, `tests/test_replica_layouts.py`
- Create: `scripts/replica_layouts.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Layout: tag: str; source: str; like: str; hidden: tuple[str, ...]; shift: int = 0; seed: int = 0; short: bool = False` and `LAYOUTS: list[Layout]`.

Rows (from the spec):

| tag | source | like | hidden | shift | short |
|---|---|---|---|---|---|
| A | 20260911_1100 | 20260918_1100 | B, G | 0 | |
| B | 20260912_1100 | 20260919_1100 | D | 0 | |
| C | 20260911_1100 | 20260919_1100 | D | 0 | |
| D | 20260912_1100 | 20260918_1100 | B, G | 0 | |
| E | 20260911_1100 | 20260918_1100 | B, G | 15 | |
| F | 20260912_1100 | 20260919_1100 | D | 15 | |
| S1-S4 | 20260904_1105, 20260905_0426, 20260905_1124, 20260905_1900 | 20260918_1100 | B, G, D, B | 0 | yes |

Camera names are `cam_X`.

- [ ] **Step 1: Write the failing tests.** `tests/conftest.py` puts `scripts/` and `src/` on `sys.path`. In `tests/test_replica_layouts.py`:
  - `test_tags_unique`: `len({l.tag for l in LAYOUTS}) == len(LAYOUTS)`.
  - `test_a_b_match_existing_pairs`: A and B equal `make_replica.PAIRS` / `HIDDEN`.
  - `test_every_source_is_a_train_recording`: every `source` has `split == "train"` in `data/raw/recordings.csv`.
- [ ] **Step 2:** Run `python -m pytest tests/test_replica_layouts.py -v`. Expected: FAIL with `ModuleNotFoundError: replica_layouts`.
- [ ] **Step 3:** Implement `scripts/replica_layouts.py` with the table above.
- [ ] **Step 4:** Run the same command. Expected: 3 passed.

### Task 2: Generalised replica builder

**Files:**
- Modify: `scripts/make_replica.py`. `build(tag, extra, seed)` becomes `build(layout: Layout, extra: int = 30, root: Path = ROOT / "data" / "replica") -> Path`. CLI: `--tags A B C ...` (default: all tags whose folder does not exist yet). `PAIRS`/`HIDDEN` stay as constants for back-compatibility.
- Test: `tests/test_make_replica.py`

**Interfaces:**
- Consumes: `Layout`, `LAYOUTS` (Task 1).
- Produces: `data/replica/<tag>/raw/{test,train,recordings,truth,sample_submission}.csv` with the same schema as today; returns the raw folder.

Rules the implementer cannot infer:
- **nows:** `like`'s real forecast nows, plus `shift`, keeping only those with `now + 30 <= last minute`.
- **Short pieces:** use every 55 min from `first + 30`, keeping only those with `now + 30 <= last`. Missing gaps: the real-layout spans that fall inside the piece's minutes, plus `extra * minutes / 615` extra gaps (at least 3).
- **RNG seed:** `layout.seed + index of the tag in LAYOUTS`. A keeps index 0 and B keeps index 1 so they reproduce today's files.
- **Hidden cameras the source never recorded:** skip them and print `skip hidden <cam>: not recorded on <source>`.

- [ ] **Step 1: Write the failing tests.** Build into `tmp_path`.
  - `test_a_reproduces_existing`: build A into tmp. Its `test.csv` and `truth.csv` must equal `data/replica/A/raw/*` (`pd.testing.assert_frame_equal`). Same for B.
  - `test_no_leak`: for each of C, D, E, S1:
    - `truth.csv` ids ⊂ hole ids of `test.csv`.
    - Hole rows have `people` NaN.
    - `train.csv` has no row with `recording == source`.
  - `test_hidden_never_released`: for C, the `cam_D` rows of the source recording in `test.csv` all have a non-null id.
  - `test_blank_after_now`: for E, no released row has `now < minute_of_day <= now + 30` for any forecast now.
  - `test_shift`: E's forecast nows == {n + 15 for A's nows if n + 45 <= 1274}.
  - `test_shift_drops_out_of_range`: a Layout with shift=600 builds and has only nows ≤ last − 30.
  - `test_short_piece_nows_fit`: S3 (134 min) has ≥ 1 now, and every now satisfies now + 30 ≤ last.
  - `test_hidden_absent_camera_skipped`: `Layout("X", "20260911_1100", "20260918_1100", ("cam_K",))` builds with 0 hidden holes and prints the skip line (use `capsys`).
  - `test_ids_unique`: hole ids are unique in every built layout.
- [ ] **Step 2:** Run `python -m pytest tests/test_make_replica.py -v`. Expected: FAIL (build signature).
- [ ] **Step 3:** Refactor `build` as specified.
- [ ] **Step 4:** Run `python -m pytest tests -v`. Expected: all pass.
- [ ] **Step 5:** Run `python scripts/make_replica.py --tags C D E F S1 S2 S3 S4`. Expected: one `replica <tag>: ... holes {...}` line per tag. A/B files unchanged (check with `sha256sum` before and after).

### Task 3: Base model columns per replica (GBM, TabPFN, fine-tuned Chronos, gap filler)

**Files:**
- Modify: `scripts/replica.py`. Add `--tags` (default `A B`) and run tags **sequentially** when the stage uses the GPU (tabpfn, chronos), in parallel otherwise.
- Modify: `scripts/replica_chronos.py`. Add `--tags`. Fold = the layout's source recording: fine-tune once per source and seed, then predict every layout that shares the source. Output: `data/replica/chronos_<tag>_s<seed>.pkl` keyed by tag.
- Modify: `scripts/chronos_imputer.py`. Accept `--tags` and write `data/replica/<tag>/chronos_ms_ft.csv`.
- Create: `configs/replica/r11v2.yaml`, `r12v2.yaml`. These copy r11/r12, with the Chronos pred path templated by `MDA_REP` (`data/replica/chronos_${MDA_REP}_s0.pkl`).

**Interfaces:**
- Produces per tag: `data/replica/<tag>/submissions/{r11v2,r12v2}*`, and the model-column csvs that `score_replica.frame(name)` reads (same files as today for A/B).

- [ ] **Step 1: Reproduction check first (this is the test).** Run `python scripts/replica.py configs/replica/r11v2.yaml --tags A B`. The `r11 pooled` line must equal `data/replica/r11_run.txt` (0.7228) to 4 decimals. A mismatch means the templating changed something: fix it before going on.
- [ ] **Step 2:** Run Chronos fine-tunes for the new sources. Command: `python scripts/replica_chronos.py --seeds 0 1 2 3 --tags C D E F S1 S2 S3 S4` (≈5 min per source and seed). Expected: one `chronos_<tag>_s<seed>.pkl` per tag and seed.
- [ ] **Step 3:** Run `python scripts/replica.py configs/replica/r11v2.yaml --tags C D E F S1 S2 S3 S4`, then the same with `r12v2.yaml`. Expected: a score line per tag. Hard fail if any tag errors.
- [ ] **Step 4:** Run `python scripts/chronos_imputer.py --tags C D E F S1 S2 S3 S4`. Expected: `chronos_ms_ft.csv` in each tag folder.

### Task 4: Zero-shot foundation-model columns per replica

**Files:**
- Create: `scripts/replica_fm_tasks.py`. Writes `data/cache/fm_tasks_replica.pkl` in the `fm_tasks.pkl` format, as `{tag: [((part, tag, now, cam), history_list), ...]}` with `part = "eval"`. The history is the camera's released values in the replica's `test.csv` up to and including `now`.
- Test: `tests/test_replica_fm_tasks.py`

**Interfaces:**
- Consumes: the replica raw folders (Task 2).
- Produces: `data/cache/fm_<model>_replica.pkl` for model in {timesfm, moirai, bolt, moirai_large, moirai_moe, tirex, toto, chronos_zs}. Same `{day: {"zero": {key: (15,)}}}` format as `fm_*.pkl`, where `day` is the tag.

- [ ] **Step 1: Write the failing tests.**
  - `test_history_stops_at_now`: for every task in tag E, `len(history) == number of released minutes ≤ now` for that camera.
  - `test_one_task_per_forecast_group`: the task keys equal the set of (now, cam) pairs among forecast holes in `truth.csv`.
- [ ] **Step 2:** Run `python -m pytest tests/test_replica_fm_tasks.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `replica_fm_tasks.py`.
- [ ] **Step 4:** Run the tests. Expected: pass.
- [ ] **Step 5:** Run each model, one at a time:
  - `.venv_fm/Scripts/python scripts/fm_forecast.py <model> fm_tasks_replica.pkl fm_<model>_replica.pkl` for timesfm, moirai, moirai_large and moirai_moe.
  - The existing main-env scripts for chronos_zs, bolt and tirex.
  - `.venv_toto` for toto.
  
  Expected: 8 pickles. If TiRex or Toto fail on short pieces, record that and continue (v26 only feeds the ranking).

### Task 5: Bank v2 + backtest

**Files:**
- Create: `scripts/bank_v2.py`. Stacks the old bank (`data/cache/bank.pkl`, unchanged) with the new replica rows (tags C-F, S1-S4) and adds the FM columns for **all** days. Test days come from the `eval` part of `fm_*.pkl`. Replica days come from `fm_*_replica.pkl`, joined on (day, now, cam, h). It adds `src_day` (the source recording, with every S tag mapped to `"short"`) and `copy` (the tag). Output: `data/cache/bank_v2.pkl`.
- Create: `scripts/backtest_validation.py`.
- Test: `tests/test_bank_v2.py`, `tests/test_backtest.py`

**Interfaces:**
- `RECIPES: dict[str, dict[kind, dict[column, weight]]]` for v10, v21zs, v21hx, v22fm, v23a, v23c, v26, v27ms and v28_23d. Weights are copied from `configs/<v>.yaml`. The forecast "chronos" slot expands to the mean of its FM columns, as in `scripts/build_fm_subs.py` FM4/FM7 and the v26 list.
- v21hx needs a `chronos_hidden` column (cross-day Chronos hidden expert, `experiments/exp_chronos_hidden.py`). It is not rebuilt per replica in this plan. If the column is missing on any day, drop v21hx from `RECIPES` and the pass bar becomes 5 pairs (the spec's own fallback). Print which applies.
- `PUBLIC: dict[str, float]`: copied from `docs/ablation_log.md` section 1.
- `predict(g: pd.DataFrame, recipe: dict) -> np.ndarray` renormalises over the columns present in each row.
- `day_score(b: pd.DataFrame, pred: np.ndarray) -> pd.Series` (per day: mean over kinds of Σ|p−y| / Σ|ref−y|).
- `pooled(scores: pd.Series, b) -> float` averages copies within a `src_day` first, then averages over source days, with the two test days counted as their own source days.
- `evaluate(bank, days) -> pd.DataFrame` (rows: recipe; columns: per-day scores and pooled).
- `agreement(pooled: pd.Series) -> dict(pairs_right: int, pairs_total: int, spearman: float)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_bank_v2_keeps_old_rows`: rows with `copy in {A, B}` or a test day equal `bank.pkl` on the shared columns.
  - `test_bank_v2_unique_keys`: no duplicate (copy, kind, cam, now, h, tod).
  - `test_fm_columns_present`: the fraction of non-null `timesfm` among forecast rows is > 0.95 on every copy.
  - `test_perfect_prediction_scores_zero`: `day_score` with `pred = y` gives 0.
  - `test_reference_scores_one`: `day_score` with `pred = ref` gives 1.0.
  - `test_recipe_renormalises_missing_column`: a frame where `tirex` is NaN on half the rows. `predict` there must equal the recipe without tirex.
  - `test_pooled_weights_source_days_equally`: synthetic scores where copies A, C and E (one source) are 1.0 and B is 0.0, with no test days, give a pooled score of 0.5.
  - `test_agreement_counts_pairs`: synthetic pooled scores give 6/6 when equal to `PUBLIC`, and 0/6 when the sign is flipped.
- [ ] **Step 2:** Run `python -m pytest tests/test_bank_v2.py tests/test_backtest.py -v`. Expected: FAIL (modules missing).
- [ ] **Step 3:** Implement `bank_v2.py`, then `backtest_validation.py`.
- [ ] **Step 4:** Run `python -m pytest tests -v`. Expected: all pass.

### Task 6: Run the backtest, report, decide

**Files:**
- Create: `docs/validation_v2.md` (and `docs/eda/validation_v2.png`).
- Modify: `docs/ablation_log.md` section 2A (row A7) and section 4. Rerun `python scripts/ablation_json.py`.

- [ ] **Step 1:** Run `python scripts/backtest_validation.py`. It prints the old check (4 days) and the new check, each with:
  - its scores for the 9 recipes,
  - `pairs_right/6`,
  - Spearman,
  - the noise floor (the spread of the score between copies of the same source day).
- [ ] **Step 2:** Write `docs/validation_v2.md`. Use plain words, put the table first, then one chart: old vs new estimate against the public score for each recipe. End with the verdict against the pass bar.
- [ ] **Step 3:** Record row A7 with the verdict (✅ adopt bank v2 / ❌ no better). Regenerate the json.
- [ ] **Step 4:** Report to the user:
  - On pass: bank v2 becomes the check for the next experiments.
  - On fail: stop, as the spec says, and propose the multivariate Chronos-2 bet.
