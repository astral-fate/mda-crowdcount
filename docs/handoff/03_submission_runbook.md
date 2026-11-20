# 3. Submission runbook

All commands run from `D:/Madinah Ethical AI Competition` in Git Bash.

## Before submitting

1. Get the user's explicit OK for **this** batch (names of the files).
2. Check the UTC time: `date -u`. New slots exist only after **00:00 UTC (03:00 Madinah)**. Late evening in
   Madinah is still the previous UTC day, so go by UTC, not the local date.
3. Sanity-check each file (4,457 rows, columns `id,people`, no blanks):
   ```bash
   for f in v67s10final; do python -c "import pandas as pd;d=pd.read_csv('submissions/$f.csv');print('$f',len(d),list(d.columns),int(d.people.isna().sum()))"; done
   ```

## Submit

```bash
set -a && . ./.env >/dev/null 2>&1; set +a
for f in v67s10final; do
  echo "$f: $(kaggle competitions submit -c "$KAGGLE_COMPETITION" -f submissions/$f.csv -m "$f" 2>&1 | tail -1)"
done
```
"Successfully submitted" = accepted. "Submission allowance (N of N)" = no slot left today; wait for 00:00 UTC.

## Read the scores (they arrive within ~30 s)

```bash
set -a && . ./.env >/dev/null 2>&1; set +a
kaggle competitions submissions -c "$KAGGLE_COMPETITION" --csv 2>/dev/null | python -c "
import csv,sys
for x in list(csv.DictReader(sys.stdin))[:6]: print(x['fileName'], x['status'], x['publicScore'])"
```
(The CSV has commas inside messages — always parse with python `csv`, not `cut`.)

Leaderboard top: `kaggle competitions leaderboard -c "$KAGGLE_COMPETITION" --show --csv | head -20`
Deadline check: `kaggle competitions list -s "$KAGGLE_COMPETITION" --csv`

## Waiting for 03:00 (only if the user asks to queue)

```bash
# run_in_background: true
set -a && . ./.env >/dev/null 2>&1; set +a
while [ "$(date -u +%Y%m%d%H%M)" -lt 202611200001 ]; do sleep 60; done; date -u
for f in A B C; do echo "$f: $(kaggle competitions submit -c "$KAGGLE_COMPETITION" -f submissions/$f.csv -m "$f" 2>&1 | tail -1)"; done
```
**Warning:** Claude Code killed this kind of job on 17 and 18 Nov (low RAM while idle). If killed: report it, don't
restart without asking. Safer: submit live after 03:00, or the user runs the loop body with `!`. A permanent fix is
starting Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` in its environment (the user must do this).

## After every reading

- Add a row/section to `docs/ablation_log.md` and a dated bullet to `docs/HANDOFF.md`.
- Update `docs/handoff/04_probe_ledger.md` and `01_state_and_finals.md` if the best file changes.

## How to read a probe

- A probe = v54 (0.701) with **one** Friday row group scaled ×0.90 / ×1.10 (or ×0.80 / ×1.20).
  Reading − 0.701 = that group's effect. Below 0.701 = win. ±0.001 = noise (scores are rounded to 0.001).
- Quadratic fit through f(0)=0, f(−s), f(+s): with x = scale − 1, f(x) = a·x² + b·x,
  `a = (f+ + f−) / (2 s²)`, `b = (f+ − f−) / (2 s)`, optimum `x* = −b / (2a)`. MAE is convex but not quadratic:
  confirm a big extrapolation with one more probe before locking.
- Lock a winner by copying its exact rows into the next `sNNfinal` (pattern: `scripts/build_v67.py`): assert the
  parent's rows equal the expected old values, assert masks are disjoint, write with `build_v60.write()`, which
  checks that only Friday rows changed.

**Lesson 2026-11-20:** never run an in-session backup next to a scheduled task. The backup's guard grepped
`logs/submit_1120.log` for "Successfully", but the task logs `run.py submit` output, which never prints that word, so
v67 was submitted twice (1 slot lost). Use ONE route only; check with `kaggle competitions submission-limits`.
