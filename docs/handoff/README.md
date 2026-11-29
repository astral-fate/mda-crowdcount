# Handoff folder: start here

Latest checkpoint: [November 22 modeling results, reproduction commands and open comparison](09_post_deadline_models.md).
Written 2026-11-19 ~12:00 Madinah (09:00 UTC). This folder is everything a new session needs to continue the
MDA Ethical AI (KAUST Academy) Kaggle competition without the old conversation. Read the files in this order:

| # | File | What it holds |
|---|---|---|
| 0 | `README.md` (this file) | Status in one screen, the deadline, and **what to do next** |
| 1 | `01_state_and_finals.md` | Scores, file lineage (v54 → v67), the two final picks and how to select them |
| 2 | `02_rules_and_constraints.md` | Competition rules + every standing user decision (secrets, never-do list) |
| 3 | `03_submission_runbook.md` | Exact commands: submit, read scores, daily cap, timing, low-memory job kills |
| 4 | `04_probe_ledger.md` | Every leaderboard probe, its reading, what is locked, what is left |
| 5 | `05_experiments_and_models.md` | The model per hole kind, Saturday experiments, what worked and failed |
| 6 | `06_next_steps.md` | Day-by-day plan to the deadline + open ideas + how to decide |
| 7 | `07_files_map.md` | Where scripts, data, logs, submissions and older docs live |
| 8 | [Saturday CPU experiments](08_saturday_cpu_experiments.md) | Measured screens, missing inputs, and production comparison protocol |

Older, longer records (still valid, more history): `docs/HANDOFF.md`, `docs/ablation_log.md` (+ `.json`),
`docs/saturday_scorecard.md`, `docs/competition_facts.md`, `docs/MADINAH_HANDBOOK.md`.

---

## Update 2026-11-20 (read this first; the status below is from 19 Nov)

- **Finals: v67s10final (public 0.621) + v68hedge (0.621).** Unchanged by everything tested on 20 Nov.
- 20 Nov tests, all logged in `docs/ablation_log.md`: G71 Saturday plausibility audit (`docs/saturday_audit.md`, no bug
  found), G72 TimesFM-3, G73 Timestral-209M + t0-gamma (all FAIL the >0.01 bar; the zero-shot forecast slot is
  saturated after 12 forecasters).
- Weights: public HF repo (made public 2026-11-29) `FatimahEmadEldin/mda-crowdcount-weights` (all production checkpoints). The 5 experiment checkpoints once blocked by the HF
  storage quota, the PyPOTS deep-impute models (`deep_impute/`) and the Chronos I/O pickles (`chronos_io/`) were uploaded
  there on 2026-11-29; a local copy stays in `data/cache/modal_backup/`. Modal competition volumes are **deleted**; don't look for them there.

## Status in one screen (2026-11-19 09:00 UTC)

- **DEADLINE: Saturday 21 Nov 2026, 23:59 Madinah = 20:59 UTC** (Kaggle metadata: `2026-11-21 20:59:58`).
  It was moved from 22 Nov; some older notes and chat said 22 Nov. **21 Nov is correct.**
- Final picks must be **selected on the Kaggle website** before the deadline (the CLI cannot select).
- **Best public: v66s10final = 0.628.** Built and ready, not yet submitted: **v67s10final** (expected ~0.622).
- **Public rank: 15th** (board moved a lot on 19 Nov: 1st 0.548, 2nd 0.581, 3rd 0.583, ... 14th 0.623, us 0.628).
  No public notebook explains it (only an EDA and the starter notebook exist); most likely heavy public probing.
- **Private (Saturday) estimate: ~0.64–0.66** from offline rehearsals. Saturday rows have **not changed since
  v64s10final (14 Nov)**; every public gain since then is Friday-only and is worth nothing on the private board.
- Today's 5 slots (19 Nov UTC) are **used**. Next slots: **20 Nov 00:00 UTC (03:00 Madinah)** and **21 Nov 00:00 UTC**.
  That is **10 submissions left in total**.

## What to do next (in order)

1. **20 Nov after 03:00 Madinah, with the user's OK:** submit `v67s10final` (command in `03_submission_runbook.md`).
   If it scores < 0.628 it becomes final pick 1. Use the other 4 slots per `06_next_steps.md` (or leave them).
2. Log the reading in `docs/ablation_log.md` and a dated line in `docs/HANDOFF.md`.
3. **Before 21 Nov 23:59 Madinah:** make sure the user has **selected 2 finals on Kaggle**:
   **v67s10final + v68hedge** (both public 0.621; see `01_state_and_finals.md`). Never a probe.
4. Optional, only if the user wants it and time allows: Saturday work (see `06_next_steps.md` §3). Bar: > 0.01 better
   on most rehearsals. Nothing currently known passes it.

## Things that bit us (read before acting)

- **Ask before every Kaggle submission.** Approval for one batch does not carry to the next.
- Claude Code **kills idle background jobs when RAM is low**. A "wait until 03:00 then submit" job was killed on two
  nights in a row. Prefer submitting live when the user is there after 03:00, or the user runs the command with `!`.
  **Never restart a killed job without asking the user.**
- The merged team is capped at **5 × days running** in total, so exactly 5 new slots appear at 00:00 UTC each day.
  Submitting before 00:00 UTC is refused ("allowance 70 of 70"). Madinah date ≠ UTC date between 00:00 and 03:00.
- D: drive is nearly full. Put large files on **F:** (`F:/limix` holds LimiX code and checkpoints).
- The user prefers plain words, short tables, and numbers. They are not a time-series expert.
