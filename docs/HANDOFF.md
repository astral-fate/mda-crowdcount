# Handoff: MDA Ethical AI (KAUST Academy) crowd-count competition

> **2026-11-19: START WITH `docs/handoff/README.md`** (the up-to-date handoff folder). This file is the older long
> record with dated notes at the bottom. Deadline is **Sat 21 Nov 23:59 Madinah (20:59 UTC)**.

Last updated 2026-11-08 ~04:30 Madinah time. Read this first in a new session, then `docs/ablation_log.md` (every
experiment and submission, one row each) and `docs/decision_probes.md` (the probe plans and their rules).

---

## 1. The task in one paragraph

13 cameras (A–M) around the Prophet's Mosque plaza count people every minute, 11:00–21:14. Two test days have holes
we must fill: **forecast** (1–15 min after an origin, rows up to the origin only), **missing** (5–20 min gaps, whole
day allowed), **hidden** (a whole camera dark all day, predicted from the others), **hidden-future** (the dark camera
1–15 min after an origin, rows up to the origin only). Score = mean over the 4 kinds of our MAE / the host's MAE
(host baseline = `data/raw/sample_submission.csv`; 1.0 = as good as the host, lower is better).
**Public board = Friday 18 Sep only** (B and G hidden). **Private/final board = Saturday 19 Sep only** (D hidden)
and it decides the ranking. Deadline Sat 21 Nov 2026 23:59 Madinah. 5 submissions per day, reset 03:00 local
(00:00 UTC). Two final picks; Kaggle keeps the better private score. A one-page visual explainer is in
`docs/figures/competition_explainer.png` (builder `docs/figures/build_competition_explainer.py`).

Data facts that matter: 6 training recordings (only 09-11 Fri and 09-12 Sat are full-length; 09-04 Fri and three
09-05 Sat pieces are short); cameras A–H on all days, **cameras I–M exist only on the two test days and start at
14:00**; Friday 18 Sep has **no camera B or G data at all**. Every forecast origin blanks all cameras for 30 min;
11 origins per test day, ~55 min apart.

---

## 2. Where we stand

| Item | Value |
|---|---|
| Best public | **v62final = 0.663** (2026-11-10, submitted from account aa1977, which shows 3rd: 1st 0.623, 2nd 0.654, then 0.675; the team account shows 0.677 until the merge). Before: **v60 = 0.677** (2026-11-10; five teams tied at 0.677 in places 4-8, we are listed 8th because ties go by date; 1st 0.623, 2nd 0.654, 3rd 0.675; snapshot data/external/leaderboard_20261110.csv). Before: v59 = 0.682, rank 4 on 2026-11-09. Before: **v57hf = 0.698** ( v54 0.701 + Friday hidden-future post-prayer windows B x0.90 / G x1.25). Earlier snapshot: v54 rank 12 (leader 0.628, 2nd 0.657, 3rd 0.691, 6th 0.695; `data/external/leaderboard_20261108.csv`) |
| Final pick 1 | **v62s10final once submitted** (= v62final Friday + Saturday camera D hidden-future with 10+3 seeds, G61; reads 0.663 by construction; until it is submitted, v62final) / **v62final** (public 0.663, submitted from aa1977; Friday = v62 = v60 + gap A1627 x1.08, gap A1726 x1.02, camera F x0.93; next candidates v63afinal / v63bfinal; fallback v60final, Friday = v60 0.677; clean alternative v61clean = v47 Friday + same Saturday; before: v59final with v59 0.682) / earlier v58final = Friday rows of v57hf + Saturday rows of v56slot (camera D with the Rawdah 20-min slot phase, G55: 8/8 rehearsal cells better); public reads 0.698 by construction (`scripts/build_v58final.py`). Rebuild it the same way whenever a new Friday best lands |
| Final pick 2 (hedge) | **v36shr** (0.715; pure production Saturday) |
| Friday per-kind (from one-kind probes, ±0.004) | forecast 0.716 · missing 0.696 · hidden ~0.760 · hidden-future ~0.620 (after v57hf) |
| Estimated Saturday (private) | ~0.64–0.66 (from Saturday rehearsals; forecast real-hole penalty is the biggest unknown) |

What v54 contains (on top of production v27ms):
- Friday hidden shrink 0.3 and hidden-future shrink 0.2 toward the host baseline (v36shr).
- Hidden = **equal mean of six TabPFN generations** (v2, v2.5, v2.6, v3, v3.5, auto=v3.5) for Friday B/G and Saturday D.
- Hidden-future = **GBM alone** (Friday B/G with 0.2 shrink; Saturday D without shrink).
- Friday camera B scaled per time block from leaderboard probes: 11:00–12:59 ×0.96, 13:00–16:59 ×0.90, 17:00–21:14 ×1.03.
- Saturday has no shrinks and no probe-learned scaling (those are Friday-specific).
- v56slot adds, for Saturday camera D only, the Rawdah slot phase (minute mod 20 + sin/cos) as TabPFN inputs
  (`scripts/build_v56slot.py`; schedule in `data/external/rawdah_schedule_nov2026.json`, September = November).

---

## 3. Rules and standing user decisions (keep these)

> **2026-11-10, second account and the team merger.** Rule 5a allows submissions from one account per person; the second account (a friend's; it holds v57hf, lbm_A_*, lbf_2025_dn, lbf_1307/1649, lbB1h_*, lb_G_*, cam_B block probes, lbh_*, lbg_A1627_up, lbg_E2006_*) is to be MERGED into the team before the merger deadline (Sun 15 Nov 2026, 23:59 Madinah) - user decision, 2026-11-10. Rule 5c(ii): a merge is allowed only if both teams' submissions together do not exceed what one team could have made by the merge date (5 a day x days running: ~75 on 15 Nov, the competition opened 1 Nov). Team account: 50 on 2026-11-10. So until the merge, ALL submissions on both accounts share one budget: ~75 - 50 - (second account's count). After the merge: 5 a day for the merged team. 2026-11-10: second account = 13 submissions (user) -> combined 63; cap ~65 / ~70 / ~75 on 13 / 14 / 15 Nov (+-5 depending on how Kaggle counts the opening day). Plan: at most ~5 more on both accounts together, merge on 14 Nov, then 5 a day. Open question: the log holds ~27 readings that are not on the team account (rows: hidden-future 4, B 1-hour 3, G blocks 2, v57hf 1, cam_B v47-base 7, forecast origins 3+2, missing A 2, gap probes 3), more than 13 - asked the user whether another account read some. Answer (2026-11-10): a THIRD account with 13 submissions (13 + 13 = 26, matches the ~27). Team 50 + 13 + 13 = 76 > 75, the highest possible cap at the 15 Nov merger deadline, so all three cannot merge; only the team + one side account can (63). Each member must also be a different real person (rule 5b). Clean final v61clean (v47 Friday + v56slot Saturday) is built as an alternative pick.
>
> **2026-11-11 update.** The merging account is **aa1977** (user confirmed; it holds v62final 0.663). Counts: team account 50 (CLI-verified, 5 a day on 1-10 Nov), aa1977 14 (13 + v62final, user count; ask them to confirm on Kaggle) -> combined 64. Cap: 13 Nov 60-65, 14 Nov 65-70, 15 Nov 70-75. Plan: NO more submissions on either account until the merge, merge on 14 Nov (64 fits even the strict count), then 5 a day for the merged team (~40 slots, 15-22 Nov) for v63as10final / v63bs10final / lbg_K1636_up (the s10 files carry the G61 Saturday rows; if neither v63 wins, submit v62s10final so it can be picked). Nothing pending changes Saturday rows, so waiting costs no private score. The third account cannot join: no more submissions there. Board 11 Nov 00:00 UTC: Metwally 0.620, Youssef 0.654, aa1977 0.663, Alsaleh 0.673, Nouser 0.674, then 0.677 (team account).
>
> **2026-11-11 23:51 UTC:** 5 more submitted from the team account (user request) -> team 55, combined 69. Merge must now be on 15 Nov (cap 70-75; 14 Nov only if Kaggle counts the opening day, cap 70). NO more submissions on either account before the merge. New best v63as10final 0.652 (2nd); next final candidate v64s10final (expected ~0.644), submit right after the merge.

- **Secrets** live only in `.env` (KAGGLE_API_TOKEN, KAGGLE_COMPETITION, S2_API_KEY, MODAL_PROFILE, HF_TOKEN,
  TABPFN_TOKEN). Never print them or write them into code, logs, commits. The teammate's Kaggle key must not be
  stored or used. HF write token never stored; HF repos private.
- **Submit to Kaggle only with explicit user authorisation** ("submit X"). Load env with
  `set -a && . ./.env && set +a`; read scores with `kaggle competitions submissions -c "$KAGGLE_COMPETITION"`
  (the CSV output has commas inside messages: parse with python csv, or read the table form).
- **Never select a probe (probe_*, dp_*, lb_*, lbf_*) as a final.** Never use the sample-submission "leak" (v35lk,
  v35lksat): it scored 0.804, confirmed a trap by its own author.
- Competition text (`docs/competition_pages_20261104.json`): submissions may not use hand labelling or human
  prediction of test records; code may be requested and is checked against the rules. Forecast and hidden-future
  holes may use no row after their origin; hidden and missing may use the whole released table (incl. the other test
  day). Training on the other test day and pretrained models are allowed.
- **User decision 2026-11-08: learning from public-board feedback (leaderboard probing) is allowed.** It changes only
  Friday rows, so it never affects the final.
- **Open risk:** many probes were submitted from a friend's account after our 5 daily slots were used. If that account
  is not on our team, Kaggle's one-account / no-private-sharing rules put the entry at risk. The user was asked to
  confirm team membership; no answer yet. Prefer our own slots.
- Deliverables go in local `.md` files, never Artifacts. Explain plainly (user is not a time-series expert).
- **GPU: local RTX 2060 6 GB** (`MDA_GPU=local`); Modal credits ran out 2026-11-02. One heavy job at a time.
  Claude Code kills background jobs when system RAM is low: **do not restart a killed job without asking**. Run
  heavy work one camera / one key per process and save progress incrementally (see `scripts/build_v50mega.py`).
- Windows scheduling: the classifier blocks creating scheduled tasks; the user runs `scripts/schedule_*.ps1` with `!`.

---

## 4. What worked (on the real board)

| Change | Public effect | Why it worked |
|---|---|---|
| Prayer-time features (lgbm_v3) | 0.885 → 0.809 | new information |
| TabPFN for hidden/hf + fine-tuned Chronos (v9) | → 0.752 | new model families |
| Cameras I–M as hidden inputs, TabPFN forecaster (v10) | → 0.728 | new information + family |
| Averaging 4 forecasters incl. zero-shot (v22fm) | → 0.723 | diverse members at fixed weights |
| Missing mix gbm .4 / TabPFN-latest .4 / Chronos gap filler .2 (v27ms) | → 0.718 | |
| Shrink toward host: Friday hidden .3, hf .2 (v36shr) | → 0.715 | hard kinds benefit; optimum hf .2 (0.3 hurt) |
| Six TabPFN generations for hidden (dp_hid6 probe) | −0.002 | diverse pretrained members, equal weights |
| Hidden-future GBM alone (dp_hfgbm probe) | −0.001 | GBM beats the 3-model average on real hf holes |
| v47 = the two above together | 0.712 | additive (disjoint rows) |
| **Leaderboard probes on Friday camera B, 3 time blocks (v54)** | **0.712 → 0.701** | learns Friday-specific truth |

Methodological wins: one-kind public probes give the per-kind score (kind = 0.716 + 4 × (public − base)); decision
probes (apply a Saturday-only method to Friday rows, read the board, decide with a rule fixed beforehand) gave the
only real-data evidence for Saturday changes; additivity holds across disjoint rows to 0.001.

---

## 5. What failed, and the lessons

**The big lessons**
1. **Offline validation cannot see gains < ~0.005.** Every change chosen on the validation bank that moved it by a
   small margin failed on the board (gates, experts, weight tweaks, replica-tuned masks, partner feature, pooled G…).
   Bar for anything new: offline gain > 0.01 on most source days, then a public test.
2. **Forecast: own-history models transfer to real holes, cross-day models do not (G44).** Zero-shot models
   (Chronos-2 zero-shot, TimesFM, Moirai) read only the camera's own history: their real-hole gap to the blend equals
   the offline gap exactly. Every model that uses other days' patterns (TabPFN, GBM, fine-tuned Chronos, the
   seasonal-ratio forecaster) is systematically worse on real forecast windows than on released windows of the same
   day. Ruled out as causes: leakage (perturbation test clean, `tests/test_forecast_invariance.py`), origin data age
   and density, prayer phase, level, trend, rise/flat/fall selection, 11-origin sampling noise, cameras I–M share.
   Real-hole forecast scores: blend 0.716, TabPFN alone 0.82, zero-shot mean 1.04; v42an (seasonal ratio in the
   zero-shot slot) 0.766 public although offline said −0.054 on 4/4 days.
3. **Rehearsals for hidden B/G mislead.** Pooled multi-camera context (G24), same-week partner (G27), cameras I–M
   cross-test-day transfer (G47: 5/5 rehearsal cameras better, public +0.011 twice, level-matched too) all passed
   rehearsal and failed on the board. B and G do not behave like the rehearsal cameras.
4. **Board-learned Friday corrections do not transfer to Saturday (G49).** The hidden model's bias per time block
   changes sign from day to day; camera D rehearsals average 1.00 in the afternoon.
5. **More compute is not the bottleneck.** Mega TabPFN ensemble (6 generations × 4 seeds × 16 estimators) moved
   hidden predictions < 1% (v50mega, not submitted). Model sizes and runtimes are small; the limits are information
   (no Friday B data, 11 forecast windows) and the slow public feedback (one day, 5 tries).

**Failed experiments (all recorded in `docs/ablation_log.md`, G-rows)**
- Hidden: per-day models + median (G25), synthetic level jitter (G26), CP tensor and time-varying ridge (G39), day-
  residual transfer from visible cameras (G40), weekday up-weighting for D (G28, within seed noise), interpolation
  fill / test-shaped masks (G34, camera-specific), oracle day-scale shows the Friday error is shape not level.
- Forecast: seasonal ratio (G43/v42an), same-day GBM (G46: 1.035 alone), shrink toward last value (v41fcs 0.718),
  six generations for the TabPFN member (v49fc 0.716), choosing among 9 zero-shot models (best combo 0.951 vs current
  0.958: nothing to gain).
- Missing: partner single-minute surprise (G33 offline −0.008, public v39pl +0.001), six generations (G45 −0.003),
  shrinks / equal weights (G42), one-sided gaps (G35, 5% of rows).
- Other: sample-submission leak (trap), glitch gate on forecast anchors (G30: sharp jumps are real), prayer times
  verified against the official Umm al-Qura API within 2.5 min (G38, no change needed), adversarial validation
  reweighting (G37, no fix), new LLM/VLM idea (no images exist; LLMs lose to TS foundation models).

---

## 6. Tools and files built (use these, do not redo)

| Path | What it does |
|---|---|
| `scripts/rebuild_finals.py` | rebuilds v36shr / v37sat / v38gpool / v39pl / v39plsat / v41fcs / v44hf3 from parent CSVs, verifies equality, writes `models/manifests/*.json` |
| `scripts/build_v40all.py`, `tests/test_v40all.py` | declarative multi-component builder with per-component row checks (pattern to copy) |
| `scripts/build_v43gen.py`, `build_v45g6.py`, `build_v48_generations.py` | six-generation TabPFN predictions from the exact production payload `data/preds/v10/tabpfn_payload.pkl`, with refit controls |
| `scripts/build_v47.py` | composes v47 from verified files |
| `scripts/build_decision_probes.py` | dp_hid6 / dp_hfgbm |
| `scripts/build_lb_probes.py [cam] [step]`, `scripts/build_lb_fc_probes.py` | leaderboard probes per camera block / per forecast origin |
| `scripts/build_v50mega.py <0|1|2|compose>` | memory-safe, resumable per-camera TabPFN ensemble |
| `run.py` | pipeline; refuses generic rebuilds of configs with `built_by` (post-hoc overrides) |
| scorers | `scripts/backtest_validation.py`, `scripts/score_replica.py` now raise on missing predictions; `src/pipeline.py` blend strict mode (`blend.strict` or `MDA_STRICT=1`) |
| `experiments/exp_*` | every experiment of this session (G24–G50) |
| `docs/ieee_lessons.md`, `research/IEEE-TrafficFlowBench/` | TrafficFlowBench methods review (state_v3 neighbour surprise, leave-day-out profiles, origin selection) |
| `docs/leaderboard_story.md`, `docs/competition_audit_20261107.md` | leader analysis; external audit and its fixes |

Tests: `python -m pytest tests/ -q` (69 passing at last run).

---

## 7. In flight / next steps

- **Done, failed:** `experiments/exp_sameday_tabpfn.py` (G50: alone 0.973, slot swap -0.002 with opposite signs by day).
- **Was running:** `experiments/exp_sameday_tabpfn.py` (G50) — TabPFN in-context on the test day's own rows before each
  origin (own-day information, the kind that transfers). If it beats the zero-shot slot offline by > 0.01 it gets a
  Friday public test; it would apply to both days (helps the final). Log `logs/sameday_tabpfn.log`.
- **Leaderboard probe plan (public rank only), base v54 (0.701):**
  - forecast origins, read so far: 13:07 ×1.10 0.706 / ×0.90 0.719 (optimum ~×1.03, tiny); 16:49 ×1.10 0.702 (hurts).
    Next: `lbf_1649_dn`, `lbf_2025_up/dn`, `lbf_1743_up/dn`, then the remaining origins (22 files built). Do NOT
    submit `lbf_1649_x120/x130` (wrong direction).
  - camera G blocks: `lb_G_{am,pm,ev}_{up,dn}` at ±30% (small counts), base v54 (verified: only cam_G rows differ).
  - 2026-11-09 readings: lbB1h_13 up 0.708 / dn 0.702, lbB1h_16_up 0.703, lb_G_pm up 0.709 / dn 0.714 -> hidden LEVELS are at
    the optimum (gains < 0.001). Hidden smoothing/sharpening (G57) also dead. Remaining probe budget goes to forecast origins
    (largest volume: 13:07, 16:49, 20:25, 17:43, 15:55) and missing camera A, plus locking v57hf.
  - Later on 2026-11-09: missing A x1.05 -0.011, forecast 20:25 x0.90 -0.004 -> v59 0.682 (rank 4). E x0.95 -0.002, F x1.05 +0.010,
    20:25 x0.80 +0.002. Missing is the most board-sensitive kind -> per-gap probes lbg_* (scripts/build_lb_gap_probes.py) are the
    main lever now; remaining forecast origins second. Saturday missing stays unchanged (A's shift is gap-specific).
  - 2026-11-10: v60 0.677 (five-way tie for 4th-8th). Gap probes on v54: A1627 x1.10 -0.021 (more than all of camera A at x1.05),
    E2006 optimum x0.97 (= v60, done). Reference-error bound: R <= ~2,970 people-minutes for Friday missing, so camera F's x1.05
    (+0.010) is at its maximum: nearly all F rows are over-predicted -> lbm_F_dn is the next strong probe. Built v61 = v60 + A1627 x1.10
    and v61final. From now on SUBMIT THE ALIGNED FINAL (vNfinal) of each new best instead of vN: identical public score, and
    Kaggle's auto-select (best public) then lands on the right Saturday rows. Next probes: lbm_F_dn, lbg_A1726/A1907 up+dn.
  - camera B in ~1-hour blocks inside 13:00–16:59 (to build), hidden-future B/G per block (to build).
  - Expected total ≈ 0.68–0.69 public with ~40 submissions. Combine winners into one file on top of v54.
- **Final picks:** keep v54 + v36shr unless a Saturday-transferable method passes a decision probe.
- Not worth doing: v48ms (missing six-gen, ~−0.0003), v50mega, v51im/v52iml (failed), forecast weight tweaks.

---

- **External data (user decision 2026-11-08, "external anyway"):** `experiments/exp_external_chronos.py` (G51) —
  Chronos-2 fine-tuned only on outside occupancy / pedestrian data (ROBOD 5-min rooms, UC Berkeley gym 10-min,
  City of Melbourne hourly; files in `data/external/`), scored as an own-history forecaster on all 8 recordings vs
  zero-shot. Ceiling analysis: a member 20% closer to the truth would be worth ~-0.016 overall, but all 9 zero-shot
  models sit within 0.97-1.04, so the realistic gain is ~0.001-0.004. Pass bar > 0.01 better than zero-shot.
  Rules: external data is not mentioned either way in the saved rules.

- **Done, failed:** external-data Chronos-2 (G51): zero-shot 0.994 -> external fine-tune 1.038 on all 8 recordings
  (better on 2/8). Outside crowd data does not help; do not retry with similar sources.
- **Rawdah schedule received** (`data/external/rawdah_schedule_nov2026.json`; user confirmed September = November): 20-min slots at :00/:20/:40, men/women periods tied to prayers, women after Isha, no men's slots before Jumu'ah on Fridays. Camera D shows a weak 20-min rhythm (G55, slot-phase test running).
- **(was) Pending input from the user: Rawdah visit slot times** (men and women separately, by weekday, any change during
  September 2026, which gates/areas). Evidence it matters (G54): on training days the big cameras roughly double at
  20:30-20:59; on Fri 18 the surge was weak (camera E none); on Sat 19 the 20:29 origin blanks exactly that window.
  Plan: per-date clock features "minutes until/since next Rawdah slot (men/women)", checked against the released
  surges, then a Friday decision probe before any Saturday use.
- **Hidden-future post-prayer probes built:** `lbh_{B,G}_post_{up,dn}` (x1.30 / x0.85 at the 12:16, 15:55, 18:33
  origins, base v54). G53: camera D shows no consistent post-prayer bias on rehearsals, so no Saturday change.

## 8. How to read a probe quickly

- One-kind change vs base: `kind change = 4 × (public − base public)`.
- Up/down pair around a base: with readings f(−), f(0), f(+) the quadratic optimum is
  `x* = −(f+ − f−) / (2 (f+ + f− − 2 f0))` in step units; MAE curves are convex but not quadratic, so bracket with a
  third step when the gain is large.
- Public scores are rounded to 0.001: a ±0.001 reading is "no difference".

> **2026-11-13:** merge attempt refused by Kaggle: "combined submission total (69) exceeds the maximum allowed (60); may be able to merge on 11/14/2026 23:28:30". Cap grows 5/day at ~23:28 (70 on 14 Nov, 75 on 15 Nov at 23:28, too close to the 23:59 deadline). Rule: NO submissions on either account before the merge (any 2+ pushes it to the last half-hour). Merge at 14 Nov 23:28, submit 5 before the 03:00 reset (v64s10final, lbg_L1538_dn, lbg_E1343_up, +2 queued probes), then 5 more after.
> **2026-11-13 23:36 local:** second refusal: max now 65, 'may be able to merge on 11/14/2026 20:36:57'. Retry at 20:37 on 14 Nov (fallback 23:29). Still zero submissions before the merge.
> **2026-11-14 20:41 UTC:** merged (team = aa1977, 6th at 0.652). Submitted v64s10final = **0.643** (expected ~0.644) -> new best, FINAL PICK 1. Other 4 refused: 'team has used its overall Submission allowance (70 of 70)' - merged total is capped at 5 x days, so 5 new slots each day from 00:00 UTC. Next: lbg_L1538_dn, lbg_E1343_up, lbg_E1436_dn, lbf_1122_dn, lbf_1122_up.
> **2026-11-15 00:04 UTC:** probes read (vs 0.701): L1538_dn 0.699 ✅, fc1122_dn 0.698 ✅, E1343_up 0.722, E1436_dn 0.704, fc1122_up 0.708. Built **v65s10final** (v64 + L1538 x0.90 + fc 11:22 x0.90, expected ~0.638). Next 5 (16 Nov 00:00 UTC): v65s10final, lbg_E1436_up, lbf_1216_dn, lbf_1216_up, lbf_1403_dn.
> **2026-11-16 00:04 UTC:** v65s10final = **0.638** (as expected), 4th; FINAL PICK 1. Probes: E1436_up 0.708, fc1216 dn 0.705 / up 0.703 (leave both), fc1403_dn 0.699 (lock). Next 5 (17 Nov): lbf_1456_dn/up, lbf_1555_dn/up, lbf_1743_dn; then v66s10final = v65 + fc1403 x0.90 + winners.

## 2026-11-17
- Probes: fc1456 0.706/0.701 (leave), fc1555 dn **0.693** (lock), up 0.712, fc1743 dn 0.711 (try up).
- Built v66s10final = v65 + fc1403 x0.90 + fc1555 x0.90 (Friday only; Saturday rows = G61). Expected ~0.628. Awaiting user OK to submit in the 18 Nov slots.
- Final picks unchanged until v66 scores: v65s10final (or v66 if it beats it) + v36shr.

## 2026-11-18
- v66s10final scored **0.628** on public. Final picks: v66s10final + v36shr hedge.
- Probes fc1743 up 0.705, fc1833 dn 0.704 / up 0.701, fc1926 dn 0.702: none beat 0.701. Forecast-origin probes are nearly exhausted.
- Built round-4 probes (scripts/build_lb_round4.py, base v54, never finals): lbf_1555_x80, lbg_K1636_x120, lbf_1403_x80,
  lbm_D_up, lbm_D_dn. Plan: submit 19 Nov; 20 Nov build v67s10final from the winners; 21-22 Nov spare/confirm.

## 2026-11-19
- Round 4 submitted 11:28 Madinah (queued job was stopped for low memory). fc1555 x0.80 0.690, K1636 x1.20 0.691 = winners; fc1403 x0.80 0.704, cam D 0.702/0.703 = no.
- Built v67s10final (expected ~0.622). Submit in the 20 Nov slots; if it beats 0.628 it becomes final pick 1.
- G64 (weighted six-gen for Saturday D hidden): FAIL, held-out −0.002 in 2/4 cells (bar −0.01, 3/4). Equal weights stay; no Saturday change.
- G65 (peak/quiet calibration for Saturday D hidden): FAIL, +0.006 (worse), 2/4. No systematic peak bias exists. Saturday rows unchanged.
- G66 (neighbour-estimate input for Saturday D hidden): FAIL, −0.003 in 3/4 (bar −0.01). Saturday rows unchanged.
- 2026-11-20: G67 seed bagging (5 seeds x six TabPFN gens) for Saturday D hidden: -0.0003 vs typical run -> FAIL; Saturday rows unchanged. C: freed 12 GB (pip cache 9.1 GB + temp).
- 2026-11-20: G69 forecast bridge (after-hole released rows, allowed by host) -> FAIL (+0.039, 1/8): interpolation across the 30-min blackout is worse than forecasting.
- 2026-11-20: v67s10final public 0.621 (best). G68 ft TabPFN FAIL (-0.0024), G70 hf anchor FAIL. Built v68hedge (pick-2 hedge: Saturday forecast = v28_23d). Backup job double-submitted v67 (guard grep missed).
- 2026-11-20: v68hedge submitted, public 0.621 (= v67, as designed). Finals to tick: v67s10final + v68hedge. 2 slots left today, 5 Sat.
- 2026-11-20: weights backup. Private HF repo FatimahEmadEldin/mda-crowdcount-weights (~27 GB: models/, chronos2_ft/
  56 of 61 Chronos-2 checkpoints incl. ALL production ones (ft_mixup x4 seeds, imp_v1), tabpfn_ft_g68/; card =
  README.md). HF private storage quota then ran out (403 "set up automatic credit recharge"), so the 5 replication
  checkpoints (rep_mask_s3, rep_mv_s0/s1), the PyPOTS deep-impute models and the mda-chronos-io root pickles are on disk
  in data/cache/modal_backup/ (2.4 GB). Modal pg-cu volumes mda-chronos-io / mda-deep-impute / mda-hf-cache DELETED
  after the backup; aselmarghni mda-hf-cache deleted earlier. Extra tests today: G71 Saturday audit (no bug),
  G72 TimesFM-3, G73 Timestral + t0-gamma (all FAIL); finals unchanged: v67s10final + v68hedge.
- 2026-11-20 ~13:00 UTC: round 5 probes on v67: A1627 x1.14 0.641, A1907 x1.10 0.645 (both worse). Today's slots used; 5 left on 21 Nov. Finals unchanged.
- 2026-11-20: G74 median combiner for D hidden FAIL; Saturday research brief in docs/saturday_research_brief.md (recommend no Saturday change).
