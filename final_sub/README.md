# Final submission: what to do

Deadline: **Saturday 21 Nov, 23:59 Madinah time.** Lower score is better.

## Files in this folder

| File | Role | Status | Public score |
|---|---|---|---|
| `v67s10final.csv` | **Pick 1** | already submitted | 0.621 |
| `v71hedge.csv` | **Pick 2** (new) | **NOT submitted yet** | should read 0.621 |
| `v70hedge.csv`, `v69hedge.csv` | not needed (earlier steps of v71hedge) | not submitted | should read 0.621 |
| `v68hedge.csv` | fallback for pick 2 | already submitted | 0.621 |

## Steps

1. **Submit `v71hedge.csv`.** Either on the Kaggle page (Submit Prediction, upload the file, description
   `v71hedge`), or from the project folder:

   ```bash
   kaggle competitions submit -c "$KAGGLE_COMPETITION" -f final_sub/v71hedge.csv -m "v71hedge"
   ```

   "Submission allowance" in the reply means no slot is left today; slots reset at 03:00 Madinah time (00:00 UTC).

2. **Check its public score is 0.621.** Its Friday rows are identical to v67s10final, so it must read the same.
   - Reads 0.621: go to step 3 with v71hedge.
   - Reads anything else, or errors: do **not** select it. Use `v68hedge` as pick 2 instead.

3. **Tick the two finals** on Kaggle (My Submissions, "Use for final score"):
   - `v67s10final`
   - `v71hedge` (or `v68hedge` if step 2 failed)

   Untick any other selected file. Kaggle scores the better of the two on the private board.

## What v71hedge is

v68hedge with only Saturday rows changed (Saturday decides the private board):

- **Camera D hidden (285 rows):** six TabPFN models refit with neighbour-camera estimate columns, plus a fine-tuned
  TabPFN v2 as a 7th model. Rehearsals: 0.5777 vs 0.5831 (test G76).
- **Forecast (1,430 rows):** two TabPFN-TS-3 variants (own history; own history + prayer clock) added as 4th and 5th
  zero-shot forecasters. Rehearsals: 0.5690 vs 0.5751 (tests G77, G78).

- **Missing gaps (246 rows):** the TabPFN part of the blend is the mean of six TabPFN models instead of one.
  Rehearsals: 0.7278 vs 0.7307; Saturday fold 0.7120 vs 0.7182 (test G45).

All three gains are under our 0.01 bar, so they are in pick 2 only. Pick 1 is the validated model. Expected gain if they
hold: about 0.003 on the total score. Built by `scripts/build_v69hedge.py`, `build_v70hedge.py`, `build_v71hedge.py`; results in `docs/ablation_log.md`.
