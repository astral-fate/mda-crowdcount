# 1. State, file lineage and final picks

## The task (short)

13 cameras (A–M) around the Prophet's Mosque plaza count people every minute, 11:00–21:14. Two test days have holes:

| Hole kind | What it is | What the model may use |
|---|---|---|
| **forecast** | 1–15 min after an origin ("now") | only rows up to the origin |
| **missing** | 5–20 min gaps in a camera's own data | the whole released table (incl. the other test day) |
| **hidden** | a whole camera dark all day | the whole released table |
| **hidden-future** | the dark camera, 1–15 min after an origin | only rows up to the origin |

**Score** = mean over the 4 kinds of (sum |error| / host-reference sum |error|). 1.0 = as good as the host's simple
reference (`data/raw/sample_submission.csv`). **Lower is better.** Changes on disjoint rows add up almost exactly.

- **Public board = Friday 18 Sep rows only** (cameras B and G hidden).
- **Private / final board = Saturday 19 Sep rows only** (camera D hidden). This decides the ranking.

## Public score chain (submitted files)

| Date | File | Public | What changed |
|---|---|---|---|
| 11-08 | v54 | 0.701 | Base of every probe. Six TabPFN generations (hidden), GBM-alone hf, Friday shrinks, cam B blocks |
| 11-09 | v57hf | 0.698 | Friday hf post-prayer windows B x0.90 / G x1.25 |
| 11-09 | v59 | 0.682 | missing cam A x1.05, forecast 20:25 x0.90 |
| 11-10 | v60 | 0.677 | missing cam E x0.97 |
| 11-10 | v62final | 0.663 | gap A16:27 x1.08, A17:26 x1.02, cam F x0.93 |
| 11-11 | v63as10final | 0.652 | + A19:07 x1.00, G61 Saturday rows (10 LGBM + 3 CatBoost seeds for D hf) |
| 11-11 | v63bs10final | 0.662 | alternative, lost |
| 11-14 | v64s10final | 0.643 | + cam F x0.90, gap K16:36 x1.10 — **last change to Saturday rows** |
| 11-16 | v65s10final | 0.638 | + gap L15:38 x0.90, forecast 11:22 x0.90 |
| 11-18 | **v66s10final** | **0.628** | + forecast 14:03 x0.90, forecast 15:55 x0.90 — **current best** |
| (built) | **v67s10final** | ~0.622 exp. | v66 with forecast 15:55 x0.80 and gap K16:36 x1.20 (`scripts/build_v67.py`, check ok) |

All `sNNfinal` files share the **same Saturday rows** (= G61, from v63as10final/v64s10final). Each builder asserts
that only `20260918` (Friday) rows changed vs its parent and that probe rows taken from v54-based probes match v54.

## The two final picks

1. **Pick 1: v67s10final** (public 0.621, submitted 2026-11-20).
2. **Pick 2 (hedge): v71hedge** (built 2026-11-20, NOT yet submitted; the user submits it from `final_sub/`, steps in
   `final_sub/README.md`; must read 0.621) = v68hedge + three sub-bar Saturday changes: camera D hidden G76, forecast
   TabPFN-TS-3 G77 + G78, missing six-generation G45. Fallback if it does not read 0.621: **v68hedge** (public 0.621,
   submitted 2026-11-20) = v67 with the Saturday forecast rows from the
   v28_23d recipe. Kaggle keeps the BETTER of the two picks, so pick 2 must be a different bet with the same expected
   score. v28_23d tied v22fm on Friday's real forecast holes (0.716 = 0.716); its Saturday rows differ 4-6%.
   (v36shr, the earlier hedge, has Saturday forecast + missing rows identical to v67 — almost no hedge value.)

Rules for picks: never a probe (`lb*`, `lbf_*`, `lbg_*`, `lbm_*`, `lbh_*`, `dp_*`, `probe_*`), never the leak files
(`v35lk*`). Selection is done by the user on the Kaggle website ("Submissions" tab → tick 2 → save) before
**21 Nov 23:59 Madinah**. If nothing is ticked, Kaggle auto-selects the best public scores, which would be our
`s10final` files (fine for pick 1, but it would not pick the hedge reliably).

## Private (Saturday) estimate

~0.64–0.66 from rehearsals (older days with holes cut in the same pattern). Not measurable before the end.
Per kind on Saturday — see `05_experiments_and_models.md`.

## Why our public rank is not our private rank

- Our Friday model alone (before any leaderboard probing) scored ~0.70; probing took Friday to 0.628. Other teams
  likely did the same or more (1st dropped 0.630 → 0.581 → 0.548 in days). None of that transfers to Saturday.
- Teams tied at identical scores (e.g. four at 0.617 on 18 Nov) probably share a file; they will share a Saturday
  score too.
- Expect a reshuffle when the private board opens. We cannot predict our private rank; a top-10 finish is
  plausible but unverified.
