# Design: a validation check we can trust (bank v2)

Date: 2026-11-04 · Status: draft for approval · Owner: Claude (builder), user approves

## Why

The current 4-day check (`data/cache/bank.pkl`, built by `scripts/bank.py`) is good at catching **big** changes, but
it has repeatedly approved **small** changes that then lost on the leaderboard:

| version | 4-day check said | public said |
|---|---|---|
| v20 (gates + hidden expert) | best of all (0.587) | worst of the line (0.757) |
| v16full (gates) | better than v10 on replicas | +0.009 worse |
| v27ms (missing weights) | -0.006 | -0.005 ✅ (one honest hit) |

We are 0.006 behind the leader (0.718 vs 0.712). Every remaining idea is a "small change" of that size, so we
cannot pick between them until the check can see differences that small. Today it cannot: it is built from only 2
replica days (one Friday, one Saturday) plus the 2 test-day folds, so one lucky day decides a verdict.

## The honest limit on "9 days"

The data has only **2 full training days** (11-09 Fri, 12-09 Sat, 11:00-21:14) and **4 short pieces**
(04-09 11:05-14:30, 05-09 04:26-08:00, 05-09 11:24-13:37, 05-09 19:00-21:44). There are no 7 more full days to add.
So "9 days" means **more masked copies, not more real days**:

| # | source day | masked like | hidden camera(s) | new? |
|---|---|---|---|---|
| R1 | 11-09 Fri | real Friday test layout | B, G | existing replica A |
| R2 | 12-09 Sat | real Saturday test layout | D | existing replica B |
| R3 | 11-09 Fri | Saturday layout | D | new |
| R4 | 12-09 Sat | Friday layout | B, G | new |
| R5 | 11-09 Fri | Friday layout, forecast "now" times shifted +15 min | B, G | new |
| R6 | 12-09 Sat | Saturday layout, shifted +15 min | D | new |
| R7 | 04-09 + 05-09 short pieces | test-like holes cut into each piece | a camera per piece | new (short, lower weight) |
| T1, T2 | the two real test days | each camera hidden / gapped in turn (cv2 folds) | all | existing |

My call: R7 pools the four short pieces into one "day" so it does not swamp the score.

What this buys: less noise from *where* the holes happen to fall (which camera is hidden, when the forecasts start).
What it cannot buy: protection from the two training days simply being unlike the test week (the test week is
6-30% busier). The test-day folds T1/T2 remain the strongest offline evidence and keep their weight.

## The success test (decided before building, so we cannot fool ourselves)

The new check is only useful if it **agrees with the leaderboard on changes we already paid for**. We have 9 public
scores whose recipes can be rebuilt from saved model outputs:
v10, v21zs, v21hx, v22fm, v23a, v23c, v26, v27ms, v28_23d (8 one-change pairs in the chain).

- **Pass:** the 6 pairs whose public gap is ≥ 0.005 (v10→v21zs +.006, v10→v21hx +.013, v10→v22fm −.005,
  v22fm→v23a +.007, v22fm→v23c +.012, v22fm→v27ms −.005) all get the right direction, and the ranking of the 9
  correlates with public at Spearman ≥ 0.7. The old 4-day check is scored the same way first, as the bar to beat.
  (My call: if v21hx's hidden expert cannot be rebuilt per replica, it is dropped and the bar becomes 5 pairs.)
- **Also report** the noise floor: how much the score moves between masked copies of the same day. A future change
  is only "real" if it beats that.
- **Fail:** if it does no better than the 4-day check, we stop, record it in the ablation log, and switch to the
  other big bet (one multivariate Chronos-2), using only public probes for decisions.

## What gets built

1. `make_replica.py` generalised: a layout table (source day, layout, hidden cameras, now-shift, seed) instead of the
   fixed A/B pair. One raw folder per replica under `data/replica/<tag>/raw`.
2. Every base model column the 9 recipes need, run fold-safe on each new replica (the replica day never in training):
   GBM, TabPFN v2/latest, fine-tuned Chronos (≈5 min per held-out day on the local GPU), zero-shot FMs, TiRex, Toto,
   chronos_ms_ft.
3. `bank.py` extended to stack all replicas + test-day folds into `bank_v2.pkl`, keeping the same columns.
4. A backtest script that rebuilds the 9 public recipes on bank v2 and on the old bank, side by side, and writes
   `docs/validation_v2.md` (plain-language table + one chart).
5. Tests first for the new code: layout generation (no hole leaks truth, hole counts match the layout, the source day
   never appears in its own training data), and bank stacking (same columns, no duplicate ids).

## Non-goals

- No new models or blend weights in this project. It only builds the measuring stick.
- No Kaggle submissions are needed (the 9 public scores already exist).

## Cost

About 2-3 days. GPU work is small (Chronos fine-tunes ≈5 min each, TabPFN minutes per replica); most of the time is
rebuilding the zero-shot FM columns per replica and checking for leaks. One heavy GPU job at a time.

## Left to the builder

File layout, seeds, how many extra gaps per replica (current default 30), chart style.
