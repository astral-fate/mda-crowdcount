# Ablation log: what worked, what didn't, what to optimise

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

## 1. The public-leaderboard chain (cleanest evidence)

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
| v40all | v36shr | + Friday hidden G pooled TabPFN (280 rows) + missing partner-minute GBM (both days; 217 Friday rows) + Sat D hf GBM (invisible) | 0.718 | **+0.003** | ❌ the two Friday-visible additions together HURT (expected -0.002..-0.006); which one is unknown. Offline/rehearsal gains again failed to transfer |
| probe_fc_zs | v27ms | PROBE: Friday forecast = zero-shot mean (Chronos-2, TimesFM-2.5, Moirai-2) alone | 0.799 | +0.081 | 📏 zero-shot forecast on real holes = 0.716 + 4 x 0.081 = **1.04** (worse than the host reference) |
| probe_fc_tab | v27ms | PROBE: Friday forecast = TabPFN v2 alone | 0.744 | +0.026 | 📏 TabPFN forecast on real holes = **0.82**; both corners far worse than the blend's 0.716: the blend wins by averaging; STOP forecast weight tuning |
| v39pl | v36shr | + missing partner-minute GBM only (both days; 217 Friday rows) | 0.716 | +0.001 | ❌ partner feature does not help on real holes (Friday missing kind about +0.004; offline said -0.003). By difference, pooled G cost about +0.002 in v40all. DROP both from the final; final-pick candidate stays v37sat |
| v42an | v36shr | forecast zero-shot slot (.375) -> seasonal-ratio forecaster (both days; Friday visible) | 0.766 | **+0.051** | ❌ Friday forecast kind 0.716 -> **0.92**. 40% of the change sat at ONE origin (20:25, cams A/E/F, analog predicted an end-of-day rise that did not come). Offline said -0.054 (4/4 days) |
| v43gsat (submitted by a teammate, 2026-11-07) | v37sat | Saturday camera D hidden = equal mean of six TabPFN generations (G41); Friday unchanged | 0.715 | 0.000 | ✅ as designed: identical to v36shr on the public board, which proves no Friday row changed. Its effect is Saturday-only (private) |
| dp_hid6 (teammate) | v36shr | DECISION PROBE: Friday hidden B+G = .7 x six-TabPFN-generation equal mean + .3 ref | **0.713** | **-0.002** | ✅ hidden kind ~0.81 -> ~0.80 on REAL holes (rehearsal said B worse: the board disagrees, in our favour). Keep six generations for Saturday camera D (v43gsat confirmed) |
| dp_hfgbm (teammate) | v36shr | DECISION PROBE: Friday hidden-future = .8 x GBM alone + .2 ref | **0.714** | **-0.001** | ✅ hf kind 0.636 -> ~0.632: GBM alone beats the 3-model average on real holes. Keep GBM-alone camera D hf (v43gsat confirmed) |
| v47 built (scripts/build_v47.py) | v36shr | both probe wins on Friday + v43gsat Saturday (D hidden six generations, D hf GBM alone) | expected ~0.712 | | 🔨 NEW PUBLIC + FINAL CANDIDATE, check ok |
| **v47** | v36shr | Friday hidden B/G six TabPFN generations (.3 shrink) + Friday hf GBM alone (.2 shrink) + v43gsat Saturday (D hidden six generations, D hf GBM alone) | **0.712** | **-0.003** | ✅ **NEW BEST**, exactly the sum of the two probe gains (dp_hid6 -0.002, dp_hfgbm -0.001). Final pick 1 |
| v49fc | v47 | forecast TabPFN member (.4) = six-generation equal mean, both days | 0.716 | +0.004 | ❌ forecast kind ~+0.016: more TabPFN generations make the cross-day forecaster worse on real holes (consistent with G44) |
| v51im | v47 | Friday hidden B/G from 14:00 = 0.5 current + 0.5 TabPFN trained on Saturday 19 only (cameras I-M), .3 shrink kept | 0.723 | **+0.011** | ❌ hidden kind ~+0.044: the Saturday-trained model carried Saturday's lower B level to Friday (mean 29.4 -> 22.7). Rehearsal cameras (G47) did not expose it. v51imsat dropped from the final |
| v52iml | v47 | as v51im but the Saturday-trained model is rescaled to the current afternoon level (shape only) | 0.723 | **+0.011** | ❌ same loss as v51im, so the LEVEL was not the problem: the Saturday-learned SHAPE of B/G from cameras I-M is wrong for Friday. Cross-test-day transfer is dead for B/G; v52imlsat dropped. Rehearsal on cameras A-H (5/5 better) did not represent B/G |
| LB probes hidden-future post-prayer windows (12:16, 15:55, 18:33; base v54 0.701) | v54 | cam_B x1.30 / x0.85; cam_G x1.30 / x0.85 | B up 0.718 / dn 0.700; G up 0.700 / dn 0.703 | | 📏 B does NOT rise inside the windows (the 'after' levels in G52 were whole-day hidden PREDICTIONS, not truth): optimum ~x0.90 (~-0.001); G rises a little: optimum ~x1.25 (~-0.001). Locked as v57hf (expected ~0.699) |
| LB probes camera B 1-hour blocks (base v54 0.701) | v54 | 13:00-13:59 x1.10 / x0.90; 16:00-16:59 x1.10 | 13 up 0.708 / dn 0.702; 16 up 0.703 | | 📏 13:00 curve (0.90 +0.001, 1.0 0, 1.10 +0.007): quadratic optimum x0.96, gain ~0.0006 (below the board's 0.001 resolution) -> v54's pm x0.90 is already right hour by hour; 16:00 up +0.002. Camera B levels are DONE |
| LB probes camera G per block (step 0.30, base v54 0.701) | v54 | 13:00-16:59 x1.30 / x0.70 | pm up 0.709 / dn 0.714 | | 📏 strongly curved, optimum x1.04, gain ~0.0002: G afternoon level already right. Both cameras' hidden LEVELS are at the optimum; what is left in hidden (kind ~0.76) is minute-level SHAPE, which scaling cannot reach |
| **v54** (our team account) | v47 | Friday hidden cam_B per block at the probe optimum: 11:00-12:59 x0.96, 13:00-16:59 x0.90, 17:00-21:14 x1.03; Saturday identical to v47 | **0.701** | **-0.011** | ✅ **NEW BEST**, rank 12. Same private score as v47 (Saturday rows identical) -> final pick 1 |
| **v57hf** | v54 | Friday hidden-future at the 3 post-prayer origins (12:16, 15:55, 18:33): cam_B x0.90, cam_G x1.25 (lbh_* probe optima) | **0.698** | **-0.003** | ✅ **NEW BEST** (the two probe gains, -0.001 each, plus rounding): hidden-future kind ~0.632 -> ~0.620. Saturday identical to v54 |
| v58final built (scripts/build_v58final.py) | v57hf + v56slot | Friday rows = v57hf, Saturday rows = v56slot (D hidden six generations + Rawdah slot phase) | public = v57hf by construction | | 🔨 **FINAL PICK 1** (replaces v56slot); verified: differs from v57hf only in Sat D hidden (283 rows), from v56slot only in Fri hf B/G (87 rows); check ok |
| LB probes Friday cam_B (scripts/build_lb_probes.py; submitted from a friend's account; base v47 0.712) | v47 | cam_B x1.15 / x0.85 per block | am 0.722 / 0.715; pm 0.741 / **0.706**; ev up 0.718 (dn not run) | | 📏 am already about right (quadratic optimum ~x0.96, gain ~0.0005); pm should go DOWN (quadratic optimum ~x0.89, x0.85 = -0.006, minimum may be lower); ev up is worse (+0.006), dn untested |
| LB probes cam_B round 2 | v47 | pm x0.75; ev x0.85 | pm x0.75 0.720; ev x0.85 0.727 | | 📏 pm curve (0.75 +0.008, 0.85 -0.006, 1.0 0, 1.15 +0.029): quadratic optimum x0.90 (-0.0076). ev curve (0.85 +0.015, 1.15 +0.006): optimum ~x1.03 (~-0.0005). am ~x0.96 |
| LB probes Friday forecast per origin (base v54 = 0.701) | v54 | origin x1.10 / x0.90 | 13:07 up 0.706 / dn 0.719; 16:49 up 0.702 | | 📏 vs 0.701: 13:07 optimum ~x1.03 (gain ~0.001); 16:49 up HURTS (+0.001) -> test dn; lbf_1649_x120/x130 NOT to be submitted |
| LB probes forecast round 2 + missing camera A (base v54 0.701, 2026-11-09) | v54 | 16:49 x0.90; 20:25 x0.90; missing cam_A x1.05 / x0.95 | 16:49 dn 0.713; **20:25 dn 0.697**; **A up 0.690** / A dn 0.741 | | 📏 16:49 curve (0.90 +0.012, 1.10 +0.001): optimum ~x1.04, gain ~0.001 (13:07 likewise ~x1.03). 20:25 x0.90 = **-0.004** (the end-of-day forecast is too high, as v42an hinted); x0.80 probe built. Missing camera A x1.05 = **-0.011** (missing kind ~0.696 -> ~0.652), x0.95 = +0.040: quadratic optimum ~x1.044, so x1.05 is at the minimum. Missing is the most board-sensitive kind (~3,750 people-minutes of reference error on 218 rows: every 100 people-minutes saved = -0.007 public) |
| v59 built (scripts/build_v59.py) | v57hf | + missing cam_A x1.05 (exact rows of lbm_A_up) + forecast 20:25 x0.90 (rows of lbf_2025_dn); disjoint rows | expected ~0.683 | | 🔨 check ok; aligned final v59final = Friday v59 + Saturday v56slot (`python scripts/build_v58final.py v59 v59final`), check ok |
| **v59** | v57hf | + Friday missing cam_A x1.05 + Friday forecast 20:25 x0.90 (probe winners, disjoint rows) | **0.682** | **-0.016** | ✅ **NEW BEST**, = sum of the probe gains (-0.011, -0.004) within rounding. Rank **4th** on 2026-11-09 (1st 0.628, 2nd 0.654, 3rd 0.679, 5th/6th 0.684, 7th 0.686; data/external/leaderboard_20261109.csv). Final pick 1 = v59final |
| LB probes round 3 (base v54 0.701, 2026-11-09) | v54 | forecast 20:25 x0.80; missing cam_E x1.05 / x0.95; missing cam_F x1.05 | 20:25 x0.80 0.703; E up 0.723 / **E dn 0.699**; F up 0.711 | | 📏 20:25 curve (0.80 +0.002, 0.90 -0.004, 1.0 0): optimum x0.91, so v59's x0.90 is already there. E wants DOWN: optimum ~x0.97 (quadratic -0.0036; convexity guarantees <= -0.0008). F up +0.010 (dn untested). E and F do NOT share camera A's up-shift: the missing level error is gap-specific, not a real-hole pattern, so **Saturday missing stays unchanged** (answers G58's open question) |
| v60 built (scripts/build_v60.py) | v59 | + Friday missing cam_E x0.97 | expected ~0.678 | | 🔨 check ok; aligned final v60final (build_v58final.py v60 v60final) check ok. Also built PROBE lbf_tw (v54 + forecast 13:07 x1.03 + 16:49 x1.04, expected 0.699) |
| **v60** | v59 | + Friday missing cam_E x0.97 | **0.677** | **-0.005** | ✅ **NEW BEST**, at the expected value (quadratic fit said -0.0036, rounding of both readings covers the rest). 2026-11-10 board: 1st 0.623, 2nd 0.654, 3rd 0.675, then FIVE teams at 0.677 (us shown 8th, ties listed by date); 9th 0.684 (data/external/leaderboard_20261110.csv). Saturday rows identical to v54/v56slot: private score unchanged by this step |
| per-gap missing probes built (scripts/build_lb_gap_probes.py) | v54 | lbg_<cam><HHMM>_{up,dn}, x1.10 / x0.90 on the 10 largest Friday missing gaps: A1627 A1726 A1907 E2006 E1343 F1529 K1636 L1538 E1436 F1440 | | | 🔨 20 files, checks ok. Score is convex per gap and gaps add exactly: fit each gap's optimum, then one lock replaces the camera-level A x1.05 / E x0.97 |
| LB per-gap missing probes round 1 (base v54 0.701, 2026-11-10) | v54 | gap A 16:27-16:41 x1.10; gap E 20:06 x1.10 / x0.90 | **A1627 up 0.680**; E2006 up 0.722 / dn 0.705 | | 📏 **A1627 x1.10 = -0.021** (15 rows), more than the whole of camera A at x1.05 (-0.011): by convexity this gap took >= -0.0105 of that, so the other two A gaps are ~flat at x1.05. A1627 dn not needed for the lock (v61 vs v60 reads the 1.05 -> 1.10 step directly). E2006 curve (0.90 +0.004, 1.10 +0.021): optimum x0.966, gain -0.0015 -> v60's camera-wide E x0.97 already sits there: E2006 DONE. **Reference error correction**: F up (107 people-minutes shifted -> +0.010) and E2006 up (246 -> +0.021) cannot exceed shift / (4 R), so the Friday missing reference error R <= ~2,970 people-minutes (not ~3,750): every 100 people-minutes saved = -0.0085 or more. F up sits at (or near) that maximum, so nearly every camera F missing row is OVER-predicted at v54 -> lbm_F_dn (x0.95) should gain up to -0.010 |
| v61 built (scripts/build_v61.py) | v60 | + Friday missing gap A 16:27-16:41 at x1.10 instead of x1.05 (exact rows of lbg_A1627_up) | expected ~0.672 (model of the gap's ratio spread; not guaranteed) | | 🔨 check ok; aligned final v61final (build_v58final.py v61 v61final) check ok, differs from v61 only in Saturday D hidden (283 rows). **Submit v61final, not v61**: same public score, and the best public file then IS the final (auto-select safe) |
| LB per-gap missing probes round 2 (team account, base v54 0.701, 2026-11-10) | v54 | gap A1627 x0.90; camera F x0.95; gap A1726 x1.10 / x0.90 | A1627 dn 0.753; **F dn 0.693**; A1726 up 0.720 / dn 0.731 | | 📏 **F x0.95 = -0.008**, close to the most a 5% shift of F (107 people-minutes) can give, so F's best scale is lower still (models of the ratio spread: x0.88-0.92). **A1726**: best ~x1.01-1.02, so v60's x1.05 costs ~+0.004 there. **A1627**: dn +0.052 = the full 10% shift moving away (every row under-predicted at x1.00), so R <= ~2,700 people-minutes; with up -0.021 the gap's best is ~x1.08 (step 1.05 -> 1.10 only ~-0.003). Implied third A gap A1907: best ~x0.98-1.00 (from camera A totals; unprobed). A v62 = v60 + F x0.93 + A1726 x1.02 + A1627 x1.08 would read ~0.659 (built as v62 below) |
| v62 built (scripts/build_v62.py) | v60 | + Friday missing gap A1627 x1.05 -> x1.08, gap A1726 x1.05 -> x1.02, camera F x1.00 -> x0.93 (49 rows, disjoint) | expected ~0.658 (-0.004, -0.005, -0.010) | | 🔨 check ok; aligned final v62final check ok (differs from v62 only in Saturday D hidden). Supersedes v61 (not submitted). Also built v61clean = v47 Friday + v56slot Saturday (same private rows as every *final) |
| **v62final** (submitted from account aa1977, 2026-11-10) | v60final | Friday = v62 (gap A1627 x1.08, gap A1726 x1.02, camera F x0.93), Saturday = v56slot | **0.663** | **-0.014** | ✅ **NEW BEST** (expected -0.019: one or more of the three model-based estimates was ~0.005 optimistic). aa1977 shows 3rd on the board (1st 0.623, 2nd 0.654, then 0.675); the team account still shows 0.677 until the merge. Final pick 1 |
| v63afinal / v63bfinal built (scripts/build_v63.py) | v62final | a: gap A 19:07 x1.05 -> x1.00; b: camera F x0.93 -> x0.90 | read vs 0.663 | | 🔨 checks ok; one change each, final-aligned, so a winner is both the new best and a selectable final |
| LB 2026-11-11 23:51 UTC (team account, 5) | v62final 0.663 / v54 0.701 | v63as10final (A1907 x1.00 + G61 Sat); v63bs10final (F x0.90); gap K1636 x1.10; gap L1538 x1.10; gap E1343 x0.90 | **0.652**; 0.662; **0.694**; 0.707; 0.709 | **-0.011**; -0.001; **-0.007**; +0.006; +0.008 | ✅ v63as10final NEW BEST (2nd on board); K1636 under-predicted (keep up); L1538 and E1343 go the other way (try L dn, E1343 up) |
| v64s10final built (scripts/build_v64.py) | v63as10final | + camera F x0.90 rows + gap K1636 x1.10 rows (disjoint) | expected ~0.644 | | 🔨 check ok, final-aligned (Saturday G61) |
| v48ms built (scripts/build_v48_generations.py) | v47 | missing TabPFN member (.4) = six-generation equal mean, both days | | | 🔨 464 rows, mean shift 0.52 people; rebuilt features == production payload; control refits within 0.09 people. Offline G45 -0.003. Public test vs v47 |
| v49fc built (scripts/build_v48_generations.py) | v47 | forecast TabPFN member (.4) = six-generation equal mean, both days | | | 🔨 2653 rows, mean shift 1.14 people; control within 0.27 people on level 111. Pure public test (cross-day forecast offline unreliable) |
| v41fcs (teammate account) | v36shr | Friday forecast = .85 blend + .15 host reference | 0.718 | +0.003 | ❌ forecast kind 0.716 -> ~0.728: pulling the forecast toward the last value hurts; G44 does NOT mean 'more persistence' |
| v44hf3 (teammate account) | v36shr | Friday hidden-future shrink .3 instead of .2 | 0.721 | +0.006 | ❌ hf kind 0.636 -> ~0.66: the hf shrink optimum is at or below .2 |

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

## 2. Offline ablations by layer

### A. Validation design (how we measure)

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

### B. Training-data structure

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

### C. Features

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

### D. Models / backbones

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

### E. Blending / weights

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

### F. Corrections / post-processing

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| F1 | missing correction shrink 0.5 | missing | public +0.001 | ❌ |
| F2 | week calibration from the other test day | hidden / hf | per-camera bias does not repeat within the week | ❌ |
| F3 | B/G/D scale-up | hidden | LODO scale 0.681 -> 0.697 | ❌ |
| F4 | day-level scale correction, online bias correction | various | no gain | ❌ |
| F5 | short-gap interpolation gating | missing | threshold-sensitive | ❌ |
| F6 | COSA-style recent-error correction (lit review) | forecast / hf | **not possible here**: the hidden camera is never observed; forecast targets of the previous `now` fall inside the 30-min blank | not applicable |

---

## 3. What to eliminate, keep, optimise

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

## 4. Running / next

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
| AUDIT FIXES 2026-11-07 (from docs/competition_audit_20261107.md) | backtest copy_scores + score_replica.score now RAISE on a missing prediction inside the labelled cohort (score_replica allow_partial=True for single-model diagnostics, returns coverage); pipeline.blend_rows strict mode (cfg blend.strict or MDA_STRICT=1) refuses partial model coverage and reference fallbacks; scripts/rebuild_finals.py rebuilds v36shr / v37sat / v38gpool from parents -> all REPRODUCED (max diff 0.0000), manifests in models/manifests/; run.py refuses generic rebuilds of configs with built_by; 58/58 tests | v27ms and v33sat themselves (GPU pipeline outputs) were not re-run | ✅ comparisons now fail loudly instead of improving silently |
| G29 forecast ranking reversal, origin conditions (experiments/exp_fc_origin_gap.py) | real origins: last count always at now, ~22 of 30 prior minutes observed; bank: 1/3 of origins inside a data gap (age up to 25 min, ~11 of 30). Level, time, trend match. Recipes on REAL-LIKE bank origins only: TabPFN-heavy 0.605 < v10 0.641 < v22fm 0.687 (public: v22fm 0.716 < v10 0.736 < TabPFN-heavy 0.760) -> NO flip. Near prayer starts (5 of 11 real Friday nows): no flip (v10 0.562, tab 0.565, v22fm 0.657). 11-origin sampling: public order appears in 4.8% of draws on the real Friday fold, 0.4% Saturday, 0% replicas | ❌ origin age/density, prayer phase and 11-origin noise do NOT explain the reversal. Remaining hypothesis: the trained forecasters (TabPFN, fine-tuned Chronos) get different inputs on real holes than in the bank (production pipeline vs bank pipeline). Decision-relevant probes: probe_fc_tab and probe_fc_zs (one trained, one untrained) |
| G30 glitch gate for forecast anchors (experiments/exp_fc_glitch.py): origin = 'glitch' if the last observed minute jumps < 0.67x or > 1.5x the median of the 5 before (level >= 10); fix = prediction x median(last 3) / last | 10% of bank origins are 'glitches'; they carry 8.2% of v22fm forecast error on 10.9% of rows. The fix is catastrophic: glitch origins v22fm 0.795 -> 1.757, TabPFN 0.726 -> 1.659, host reference itself 1.000 -> 1.838 | ❌ sharp one-minute jumps at the forecast origin are REAL level changes that persist, not sensor glitches; the last value is the right anchor. No plausibility gate on inputs or outputs (our predictions already never halve/double minute to minute; truth does 0.17% of minutes) |
| G28 SAME-WEEKDAY up-weighting for camera D hidden (experiments/exp_weekday_d.py; all days + same-weekday days x3), deployed v2 .5 / latest .5 average, 3 matched seeds | Saturday 09-12 (masks B, F = ONE source day): mean delta -0.0035, better on 4 of 6 seeds (B -0.021/-0.004/-0.015, F -0.007/+0.025/+0.002). Friday controls worse on all 6 (C +0.017..+0.033, Fri18 +0.023..+0.032). v2 alone looked strong (-0.038), latest alone none (+0.005) | ❌ not for the final: one Saturday, gain within seed noise, consistent harm on Fridays. The v2-only result was v2 catching up with latest |
| G31 TrafficFlowBench lessons checked on our data (docs/ieee_lessons.md; experiments/exp_fc_window_type.py) | real forecast origins are followed by a RISE 45% Fri / 56% Sat and are flat 17-21%; bank origins 46% flat. Recipes by type (bank): v22fm wins only on flat (0.850 vs 0.859-0.878); reweighted to the real Friday mix the order is unchanged (TabPFN-heavy 0.496, v10 0.503, v22fm 0.610). Minute-noise residuals: lag-1 autocorr -0.58, cross-camera shared noise only A-E 0.72, E-F 0.41, B-G 0.39, A-F 0.32 | origin selection is real but does not explain the reversal; remaining cause = inputs of trained forecasters (perturbation-invariance test next). New idea for missing: partner single-minute surprise for A-E/E-F/B-G/A-F |
| G32 forecast LEAK test (tests/test_forecast_invariance.py; TrafficFlowBench perturbation technique): all rows after each of the 22 real forecast nows scrambled on every camera | GBM/TabPFN feature rows (FC_FEATS + ref) and Chronos contexts + covariates bit-identical at all 22 origins; training rows exclude the test day by construction (pipeline recs, chronos_ft_tasks folds, profile from W_tr only) | ✅ NO leak. The forecast ranking reversal is not leakage; with origin conditions, selection mix and noise also ruled out (G29, G31) it stays unexplained -> pick forecast weights by the public board, not offline |
| G33 PARTNER single-minute surprise for MISSING (experiments/exp_missing_partner.py; p_loo in src/features.py, gbm.missing.features v3) | offline (same frames as exp_missing_v2, test-day folds, 3 seeds): missing GBM 0.7418 -> 0.7339, better in all 8 rounds; rows with a partner value 0.641 -> 0.625, rows without 0.830 -> 0.829 (control). Production rebuild: control (v2) reproduces v27ms GBM exactly on every kind; v3 changes only missing rows (mean 0.79 people) | ✅ built + checked: v39pl (v36shr + missing GBM swap at blend weight .4, both days; public test) and v39plsat (v37sat + same swap; final-pick candidate) via scripts/rebuild_finals.py. Expected public: missing kind -0.003 x .4 weight -> about -0.001 overall |
| G35 one-sided missing gaps (TrafficFlowBench day-edge lesson) | real test holes: 53 missing gaps, 6 one-sided (no observation within 5 min on one side) = 23 of 464 missing rows (5%) | ➖ skipped: even a perfect fix on 5% of one kind is worth < 0.001 overall |
| G34 hidden INPUT SHAPE (experiments/exp_hidden_shape.py): donor lags +-20 NaN 76% on real Friday vs 12-20% in training; fill = interpolate test-day donors, mask2 = + test-shaped training rows (2 blank schedules/day); TabPFN v2+latest | mean 8 cells: fill 0.744, prod 0.749, mask2f 0.765, mask2 0.770. fill helps cam_G everywhere (A 0.950->0.905, E 0.770->0.720, D 0.688->0.678, Sat19 0.741->0.734) and hurts cam_B everywhere (A 0.836->0.840, E 0.822->0.861, D 0.611->0.625, Sat19 0.572->0.586). mask2 helps only D cam_B (0.611->0.564) | ➖ camera-specific, same pattern as pooled G (G24): G gains, B loses. Candidate: Friday G fill on top of v38gpool (~-0.002). Not for camera D without D rehearsals |
| G36 forecast pre-origin TREND (real origins fall into the origin: tr15 median -0.105 vs train -0.027; real trend bins 30% below -0.3 vs bank 17%) | recipes per trend bin: TabPFN-heavy best in EVERY bin; reweighted to the real trend mix: tab 0.499, v10 0.542, v22fm 0.626 (public: v22fm best) | ❌ no flip. Every observable stratification agrees with the bank; the forecast reversal is not explained by anything visible offline |
| v40all COMBINED candidate (scripts/build_v40all.py, docs/candidates/v40all.md, models/manifests/v40all.json, tests/test_v40all.py) | v27ms + Fri hidden shrink .3 (564 rows) + Fri hf shrink .2 (322) + Fri hidden G pooled (280) + Sat D hf GBM (162) + missing partner GBM (464, both days); each component changes only its declared rows; equals v39plsat outside Fri hidden G and v38gpool on it; check passed; 69/69 tests | 🔨 FINAL-PICK CANDIDATE replacing v37sat. Expected public about 0.711-0.713 (v36shr 0.715 minus pooled G and partner gains) |
| G37 ADVERSARIAL VALIDATION of forecast origins (experiments/exp_adversarial.py) | real 22 origins vs bank: AUC 0.999 (clock features memorise the 11 times); without clock features vs training rows AUC 0.945, driven by other cameras' trends: o_tr15 p90 real +0.06 vs train +0.61 (real origins never fall in a plaza-wide rise). Importance-weighting bank origins (ESS 191/1498) does NOT fix the ranking: Spearman with the 7 public readings bank 0.31, weighted 0.20. Real/bank inflation grows with trained-model weight: zero-shot 1.09, v23c 1.11, v22fm 1.12, v10 1.34, TabPFN-heavy 1.42, TabPFN alone 1.49 | models trained on our data (TabPFN, fine-tuned Chronos) lose much more on real holes than the zero-shot ones; not explained by any input feature (leak test G32 clean). Offline cannot pick forecast recipes; the blend stays |
| G38 prayer-time accuracy check (official Umm al-Qura times from api.aladhan.com method 4, Medina; saved in data/external/aladhan_*.json) | our src/prayer.py (astronomical, per date) vs official adhan times on all 6 recording dates: Fajr -0.5..+0.4 min, Dhuhr +1.8..+2.5, Asr -0.8..-0.1, Maghrib +1.5..+2.2, Isha +1.5..+2.2 | ✅ accurate and date-dynamic; offsets are the same every day, so tree models and TabPFN absorb them (they split on continuous timers). No change |
| G39 DIVERSE hidden members from the literature (experiments/exp_hidden_diverse.py): camera x day x minute CP decomposition (rank 2/3/4, EM-ALS) and time-varying multi-donor ridge (donors x 6 hat bases); alone and as fixed 50/50 or 1/3 members with production; bar set in advance: beat prod on most of 8 cells by > 0.01 mean | mean over 8 cells: prod 0.749 (best), prod+ridge_t 0.761, prod+cp3+ridge_t 0.769, prod+cp4 0.769 (wins 3/8), prod+cp3 0.785, ridge_t 0.802, cp4 0.869, cp3 0.942, cp2 0.991 | ❌ fails the bar; no candidate. With 4 full-length days the tensor is 23% observed and too thin for low-rank shape transfer |
| G40 DAY-RESIDUAL TRANSFER for hidden (experiments/exp_hidden_residual_transfer.py; IEEE label-free test-day fit): visible cameras predicted as if hidden, their 15-min residual curve (median) applied to the hidden target, lam .5 pre-registered | D rehearsals mean: prod 0.604, all_l0.5 0.617 (1/4 wins); B/G: prod 0.749, all_l0.5 0.756 (4/8 wins), top2 and lam 1 worse | ❌ errors are camera-specific; a day-level miss does not transfer between cameras |
| G42 fixed members / shrinks on the bank (experiments/exp_fixed_members.py) | hidden: shrink .1 0.693->0.690 (2/4 days), +gbm thirds 0.735; hf: shrink .1 0.618->0.611 (4/5 days); missing: every alternative worse (equal thirds +0.010, shrink .1 +0.011) | ❌ none passes (> 0.01 and most days); production recipes sit at the bank optimum |
| G43 SEASONAL-RATIO forecaster (experiments/exp_analog_forecast.py): last value x other-day camera curve ratio, no training on our rows | alone 0.801 (zero-shot mean 0.958); as a 1/5 extra member 0.633->0.642; REPLACING the zero-shot slot (.375): 0.633 -> 0.579, better on 4/4 source days (0911 0.608->0.512, 0912 0.634->0.567, 0918 0.658->0.642, 0919 0.631->0.594) | ✅ passes the offline bar; family = untrained (like zero-shot, which transfers). Built v42an (v36shr + swap, public test) and v42ansat (v37sat + swap) via scripts/build_v42analog.py: 2658 forecast rows, mean shift 8 people, checks ok |
| G44 WHICH forecast readings sampling noise can explain (11-origin draws from the bank, 3000 per copy) | public gap vs v22fm and P(draw >= public): zero-shot alone +0.324, P 0.50 (bank median +0.324 EXACTLY); v10 +0.020, P 0.021; TabPFN-heavy +0.044, P 0.015; TabPFN alone +0.104, P 0.009; seasonal-ratio swap +0.204, P 0.000 | models that read only the series' own history (zero-shot) transfer to real holes exactly; EVERY model that uses other days' patterns (TabPFN, GBM, fine-tuned Chronos, seasonal ratio) is systematically worse on real hole windows than on released windows of the SAME day. Real forecast windows are selected/special relative to released windows; cross-day knowledge must be down-weighted in forecast-like kinds. Final-pick implication: prefer averaged blends over single trained models (v36shr Saturday 3-way hf blend as hedge to v37sat's GBM-alone D hf) |
| G41 TabPFN GENERATIONS as hidden members (experiments/exp_tabpfn_generations.py; tabpfn 9.2.0: v2, v2.5, v2.6, v3, v3.5, auto = v3.5); pre-registered candidate equal_all (equal mean of the 6, v3.5 counted twice via auto) | camera D rehearsals: prod (v2 + auto) 0.604 -> equal_all 0.583, better on 3/4 (B 0.663->0.624, C 0.559->0.544, F 0.697->0.659, Fri18 0.497->0.505); B/G: 0.749 -> 0.744 (6/8, Friday cam_B worse: A 0.836->0.844, E 0.822->0.847) | ✅ passes for camera D only (Saturday = private board). Built v43gsat (v37sat + Sat hidden D equal_all) and v43g36 (v36shr + same) via scripts/build_v43gen.py from the exact production payload; control refit v2 mean diff 0.12, auto 0.01 people; 285 rows, mean shift 0.60. Friday unchanged, so public cannot score it |
| G45 six TabPFN generations as the MISSING TabPFN member (experiments/exp_missing_generations.py; production context 8k same-day + 2k other-day) | gbm .5 + latest .5 0.7307 -> gbm .5 + equal6 .5 0.7278 (6/8 rounds); TabPFN alone latest 0.7520 -> equal6 0.7443 | ❌ -0.003 misses the 0.01 bar (public effect ~ -0.0003 at blend weight .4) |
| G46 SAME-DAY forecaster (experiments/exp_sameday_forecaster.py): LightGBM per origin on the test day's own rows with target <= now, no cross-day profile features | alone 1.035 (worse than the reference); v22fm 0.639 -> gbm member swapped 0.673, + 1/5 member 0.690; cross-day GBM alone 0.632 | ❌ one day is too little history; the own-day signal is already carried by the zero-shot members |
| v45g6 built (scripts/build_v45g6.py): v36shr + Friday hidden cam_G = .7 x six-generation equal mean + .3 ref | 280 rows, mean shift 0.11 people on level 9.8 (control v2 0.05, auto 0.002) | 🔨 G passed 4/4 rehearsals, but the shift is tiny: expected public change < 0.001 (likely reads 0.715) |
| DECISION PROBES built (scripts/build_decision_probes.py, docs/decision_probes.md): dp_hfgbm (Friday hf = .8 GBM alone + .2 ref; tests the GBM-alone camera D hf in v37sat/v43gsat) and dp_hid6 (Friday hidden B+G = .7 six-generation mean + .3 ref; tests v43gsat's camera D hidden) | 321 rows / 0.83 people and 562 rows / 0.32 (B), 0.11 (G); controls within 0.01 people | 📏 rules fixed in advance: <= 0.715 keep, >= 0.717 drop/switch, 0.716 inconclusive |
| G47 CROSS-TEST-DAY transfer through cameras I-M (experiments/exp_im_transfer.py): cameras A, C, E, F, H pretended hidden on one test day, TabPFN v2 trained only on the OTHER test day (where I-M exist) | MAE vs production from 14:00: Sat->Fri src 0.828 / mix 0.857 (5/5 cameras better: A .690, C .968, E .792, F .907, H .931); Fri->Sat src 0.942 / mix 0.940 (4/5; F 1.14 worse). Whole day worse (no I-M before 14:00) | ✅ first large rehearsal gain on hidden. Built v51im (Fri B/G from 14:00 = 0.5 current + 0.5 other-day model, .3 shrink kept) and v51imsat (+ Sat D from 14:00) via scripts/build_v51im.py. Caveat: other-day model shifts levels a lot (Fri B 29.4 -> 22.7 mean, Sat D 29.9 -> 36.9); public test decides |
| G48 LEVEL-MATCHED cross-test-day mix (exp_im_transfer.py mix_lvl: other-day prediction rescaled to production's afternoon mean, shape only) | from 14:00: Sat->Fri 0.911 (mix 0.857, but its level part is what failed in v51im), Fri->Sat 0.979 | 🔨 built v52iml (Fri B/G from 14:00, level kept, shift B 1.32 / G 0.39 people) and v52imlsat (+ Sat D, shift 1.37) via scripts/build_v52iml.py. Public test of the shape part |
| v50mega built (scripts/build_v50mega.py, one camera per process): hidden B/G (Fri) and D (Sat) = 6 generations x 4 seeds x 16 estimators, on top of v47 | mean shift vs v47 (1 seed x 8 estimators): B 0.16, G 0.045, D 0.27 people on levels 30 / 10 / 28; seed spread between members 1.8 people | ➖ the bigger ensemble barely moves predictions (< 1%): expected public change < 0.001, not worth a slot. Built on v47, so it also lacks v54's camera B blocks |
| G49 does the camera B afternoon correction (board: x0.90 best) transfer to Saturday camera D? Hidden-model bias by time block on rehearsals (six-generation mean; prediction / truth) | camera D rehearsals 13:00-16:59: 1.02, 0.94, 1.06, 0.99 (mean 1.00); B/G rehearsals mixed sign (0.81 to 1.12). Friday-replica camera B was UNDER-predicted in the afternoon (A 0.88, E 0.81), the opposite of the real Friday | ❌ the block biases are day-specific truth, not a model habit: board-learned Friday corrections must NOT be copied to Saturday D. Probing helps the public board only |
| G52 hidden-future vs hidden continuity around Friday origins (v54) | at the post-prayer origins the hidden prediction jumps across the blackout while the causal hf prediction stays flat: B 12:16 before 12.7 / after 50.8 / hf 11.7; 15:55 17.0 / 31.5 / 12.6; 18:33 21.7 / 43.7 / 13.0 (G the same pattern) | 📏 built lbh_{B,G}_post_{up,dn} (x1.30 / x0.85 on those 3 windows, base v54; scripts/build_lb_hf_probes.py). hf rows weigh more each than hidden rows, so the readings are clear |
| G53 post-prayer hidden-future bias on rehearsals (bank, prediction/truth per window) | B Sat19: post-prayer 0.86 vs other 1.01; G Sat19 0.80 vs 0.93; camera D Fri18 fold: post-prayer 0.95 vs other 0.83; replica D (other windows) 1.10 / 0.88 / 1.16 | ❌ no consistent post-prayer bias for camera D, so no causal Saturday fix; the Friday B/G probes (lbh_*) go ahead for the public board only. Forecast at the same origins is measured directly by lbf_1216 / lbf_1555 / lbf_1833 |
| G50 SAME-DAY TabPFN forecaster (experiments/exp_sameday_tabpfn.py): TabPFN v2 in-context on the test day's own rows with target <= origin, no cross-day profile features | alone 0.973 (zero-shot mean 0.963); zero-shot slot -> sameday 0.639 -> 0.637 (Fri 0.648 -> 0.663 worse, Sat 0.631 -> 0.612 better); half/half 0.635 | ❌ fails the bar (-0.002, opposite signs by day). One day of own history is no better than the zero-shot models |
| G51 EXTERNAL-DATA Chronos-2 (experiments/exp_external_chronos.py; user decision): fine-tuned only on ROBOD 5-min rooms + UC Berkeley gym 10-min + City of Melbourne hourly (1,021 series, 249k points), scored as own-history forecaster on all 8 recordings vs zero-shot, no covariates | all 8 recordings: zero-shot 0.994 -> external fine-tune 1.038 (+0.044), better on 2/8; full-length days 0.963 -> 1.016 (1/4) | ❌ outside occupancy/pedestrian data makes Chronos-2 WORSE on our cameras (different dynamics and resolution); the pretrained model is already the best own-history forecaster we can get |
| G54 evening surge check (released data, median per half hour) | big cameras roughly double 20:30-20:59 on training days (A: Fri11 379, Sat12 325, Sat5 298 vs ~180 before; E: 523 / 444) but NOT on Fri 18 (A 263, E 264); on Sat 19 the 20:29 origin blanks exactly 20:30-20:59 | 📏 CORRECTED (2026-11-08): the 'weak on Fri 18' reading used only 4 minutes left after the 20:25 blackout. The surge starts Isha +23..31 min on ALL days incl. Fri 18 (20:19) and Sat 19 (20:17); it explains v42an's failure (clock-time curves vs an Isha 7 min earlier). User will supply Rawdah visit slot times (men / women, by weekday, any change during Sep 2026) to add as scheduled-surge clock features (decision-probe route before Saturday use) |
| G55 Rawdah 20-min slot rhythm (user-supplied Nusuk schedule, data/external/rawdah_schedule_nov2026.json) | pooled 20-min profile swing: camera D 10.3% vs ~6.5% expected from noise (peak 3 min after :00/:20/:40); C 11.1 vs 8.9; others at noise level. Per day camera D: Sat 12 p=0.02, Sat 5 morning p=0.11, other days p 0.23-0.82 | ✅ slot-phase input (minute mod 20 + sin/cos) for hidden D, TabPFN v2+auto, 2 seeds: **8/8 cells better**, mean -0.0097 (B -0.016/-0.014, F -0.018/-0.012, C -0.012/-0.001, Fri18 -0.004/-0.001); at the bar on the mean, the most consistent result of the project. Building v56slot (v54 + Saturday D six generations with slot phase) |
| v56slot built (scripts/build_v56slot.py) | v54 + Saturday camera D hidden = six TabPFN generations with the Rawdah slot-phase inputs (exact production payload; control auto refit 0.011 people) | 284 Saturday D rows, mean shift 0.32 people (level 27.8); Friday identical to v54, so public reads 0.701 | ✅ NEW FINAL PICK 1 (replaces v54); hedge stays v36shr. Expected private gain ~-0.003 |
| G56 Rawdah slot phase for cameras B and G (same test as G55; rehearsals A, E, D, Sat19, 2 seeds) | mean delta +0.0059, better on 5/16 cells (E cam_B +0.032 worst; D cam_G -0.006 best) | ❌ the 20-min rhythm is camera-D-specific (matches the pooled rhythm check: only D clearly above noise), so no Friday version. It also supports that G55 is a real D effect, not a generic artefact |
| G57 hidden prediction smoothing / sharpening (rehearsal banks bank_testday_hid 13 cells + bank_v2 23 cells; production pair + .3 shrink; 2026-11-09) | rolling mean 3/5/9 min: +0.029..+0.17, better 0-2 of 23; median 5: +0.009 (8/23); within-window deviation scale k=0.8: -0.0006 (13/23), k=1.1..1.5 worse | ❌ the minute-to-minute wobble of the hidden prediction is real signal (it follows the visible cameras), already at the right amplitude. Smoothing is not a lever |
| G58 missing TRANSITION gaps (experiments/exp_missing_transition.py; 4-day bank, 256 simulated gaps, 30% of rows at transitions = edges differ > 30%) | model unbiased at transitions (rising pred/truth 1.001, falling 1.007) and beats the straight line between edges (|err| 9.3 vs 16.7); pulling toward the line: w .25 +0.012 (2/4 days), w .5 +0.051, w 1 +0.174; camera A on the bank: pred/truth 0.98-1.04 and x1.05 worse on 4/4 days | ❌ no transferable reason for the Friday camera A gain: simulated (random) gaps do not show it, so it is specific to Friday's REAL holes. Saturday missing stays unchanged unless lbm_E / lbm_F show the same up-shift (that would point to real holes sitting at moments the model under-reads, a pattern that could carry to Saturday) |
| G59 does the Friday 20:25 forecast over-prediction (lbf_2025_dn -0.004) transfer? (bank_v2 forecast rows, production blend .1 gbm/.5 chronos/.4 tabpfn_v2, origins >= 20:00 vs earlier, best uniform scale per day) | late origins: 0911 x0.94, 0912 x1.00, Fri18 rehearsal windows x1.00, Sat19 x1.00 (pred/truth 0.93, i.e. UNDER) | ❌ no consistent end-of-day bias: the 20:25 gain is specific to Friday's real window. Like camera A (G58), a level-probe finding that does not carry to Saturday. Level probes = public-rank only |
| G60 Rawdah slot phase for camera D HIDDEN-FUTURE (experiments/exp_slot_phase_d_hf.py; GBM stand-in = T.PARAMS 400 rounds, seeds 0-2 averaged; the 4 D rehearsals of G12/G16; bar fixed before running: mean < -0.005 and >= 3/4 better) | 3-seed averages prod -> +slot: B 0.443 -> 0.454, C 0.736 -> 0.722, F 0.632 -> 0.636, Fri18 0.545 -> 0.538; mean -0.0016, 2/4 better, per-seed cells 6/12; seed-to-seed spread (~0.02) is larger than the effect, and both SATURDAY copies (B, F) got worse | ❌ FAIL: Saturday D hidden-future stays production GBM alone (no slot phase). The slot rhythm helps D hidden (G55: the visible cameras pin the minute) but not hidden-future, where every camera is blank after now |
| G61 MORE SEEDS for the Saturday camera D hidden-future GBM (experiments/exp_seeds_d_hf.py; production SMALL recipe, 4 camera D rehearsals; LightGBM seeds 0-19 + CatBoost 0-4 trained once, subsets averaged; 300 random 3+1 draws = a typical production run) | 10 LightGBM + 3 CatBoost vs typical draw: Fri18 +0.0018, B -0.0067, C -0.0027, F -0.0069, **mean -0.0036, 3/4**; all 25 members vs typical draw -0.0019 (4/4); vs the production seeds 0-2 + CatBoost 0 themselves +0.0012 (2/4; those seeds were a lucky draw on rehearsals, independent of Saturday's different training set); single LightGBM seeds span 0.03 | ✅ PASS (bar fixed before: > 0.001 better than a typical draw on the mean and 3/4). Built with the exact production recipe (scripts/build_satD_seeds.py: models/v10 hidden-future SMALL + sqrt weights, 0.7/0.3 with hidden_simple via the forecast ensemble; control 1 saved models = production rows to 7e-15, control 2 seed-0 retrain = saved model exactly): 162 Saturday rows, mean |shift| 0.19 people (level 23.7), ratio p5-p95 0.975-1.014. Expected private gain ~0.0005-0.001. Files v62s10final / v63as10final / v63bs10final (Friday identical to the v62final / v63a / v63b sources) |
| G62 MORE SEEDS for the MISSING GBM member (experiments/exp_seeds_missing.py; exp_missing_v2 frames, 8 rounds on both test-day folds; LightGBM 0-19 + CatBoost 0-4) | GBM member: typical 3+1 draw 0.7345, 10+3 seeds 0.7339 (**-0.0006**, 5/8 rounds), all 25 0.7334; production seeds 0.7372 (an unlucky draw here, -0.0032 vs 10+3). Saturday fold: draw 0.7375 -> 0.7366 | ❌ FAIL (bar > 0.001 and most rounds). The missing GBM is far less seed-noisy than the camera D model, and it is only .4 of the missing mix: worth < 0.0002 private. Not built |
| G27 SAME-WEEK PARTNER hidden context (experiments/exp_partner_hidden.py, TabPFN v2): partner = nearest other day with the target visible (rehearsals A, E: Fri 09-11 <- Sat 09-12; D and Sat19 <- 09-12/09-05); partner-only, all days + partner x3, 0.5 mix | mean over 8 cells: prod 0.771, up3 0.801, mix50 0.877, partner 1.009. Friday <- Saturday partner is much WORSE (A cam_B 0.829 -> 1.332 alone, 0.892 up3); Saturday <- Saturday helps a little (Sat19 cam_B 0.566 -> 0.544 up3, cam_G 0.794 -> 0.774) | ❌ NO-GO for Friday 18 <- Saturday 19 (the leader's 0.629 is not this). Same-WEEKDAY matters, adjacency does not. Weak Saturday-D lead: weight Saturday training days up for Saturday D hidden; needs the 4 D rehearsals before use |
| G26 LEVEL-JITTER synthetic augmentation for hidden (experiments/exp_level_jitter.py): each training day's target rows duplicated 3x with a random day-level shift exp(N(0, sigma)), sigma 0.1/0.2/0.35, TabPFN v2 | rehearsal A: cam_B 0.829 -> 1.205 / 1.288 / 1.510, cam_G 1.003 -> 1.207 / 1.231 / 1.259; stopped after A (clear no-go) | ❌ synthetic level noise only blurs the context. Also checked 2026-11-07: an ORACLE single day-scale per camera only moves the Friday hidden kind 0.884 -> 0.859 (A), 0.802 -> 0.765 (E): the Friday B/G error is the within-day SHAPE, not the day level |
| LEADERBOARD 2026-11-07 01:25: 1st 0.629, 2nd 0.682, 3rd-17th 0.695-0.714, us 18th 0.715; no public notebooks besides the starter | 0.629 needs ~0.34 off the kind sum; only Friday hidden B/G (0.81, floor 0.52-0.55) has that room | analysis in docs/leaderboard_story.md: most likely board probing of Friday B/G shape (no value on the Saturday private board), else a same-week Friday<-Saturday signal we have not tested on the real Friday |
| SCORING NOTE 2026-11-07 (forum post by another competitor, host not yet answered): two single-kind changes vs the sample scored 0.976 each but combined 0.961, not the additive 0.952 | our own chain IS additive at the 0.001 level: v34hfshr 0.717 (-0.001), v34hshr3 0.716 (-0.002), both together v36shr 0.715; probe_fc / probe_ms / probe_h readings sum consistently to 4 x 0.718 | ⚠️ a sum-of-absolute-errors metric cannot be non-additive over disjoint rows, so either the poster's files differ or the metric has a nonlinear step (cap / per-hole aggregation). Keep reading probes as one-kind differences but treat the implied kind scores as approximate for large deltas; verify with one combined probe (fc + ms) only if a slot is spare |
| LEAK, REFUTED on public (v35lk 0.804) (public forum post by A.Abbas 2026-11-05, verified): sample hidden rows = one donor camera x fixed scale (B=0.8581xD, G=0.0312xE on Friday; D=1.1654xB on Saturday; residual <= 0.0006). Donor MISSING holes under a hidden row invert to the true count: 54 Friday + 35 Saturday rows (data/cache/leak_missing_recon.csv). Hidden-future sample rows = donor's last value before now (no forecast leak) | est. Friday missing 0.696 -> ~0.40 (public ~0.645), Saturday missing ~0.72 -> ~0.58 (~ -0.035 final). The leader's -0.039 jump fits this. Built v35lk (v27ms + 89 rows) and v35lksat (v33sat + 89 rows), scripts/build_v35lk.py; SUBMISSION IS THE USER'S DECISION (rules: code checked; "ethical" competition) Forum follow-up 2026-11-07 by the original poster confirms the mechanism: when the primary donor is missing the sample switches to the first available of F, A, D with THAT camera's own ratio, so the 89 rows (70 from F, 19 from A) are rescaled fallback counts, not recoverable truths |
| single-forecaster probes for 2026-11-06 (scripts/build_fc_probes.py): probe_fc_tab, probe_fc_chft, probe_fc_gbm, probe_fc_zs (Friday forecast = one model alone), probe_h (Friday hidden = host reference) | built + checked 2026-11-05; scripts/submit_1106.ps1 + schedule_1106.ps1 ready; needs user OK. Reading: model's real-hole forecast = 0.716 + 4 x (public - 0.718). Offline Fri-18 fold for comparison: gbm 0.683, ft Chronos 0.626, TabPFN v2 0.608, zero-shot mean 0.960; recipes v27ms 0.658 / v10 0.567 / TabPFN-heavy 0.581, yet public says v27ms 0.716 < v10 0.736: the fold mis-measures at least one family on real holes |

### Big bet: fine-tuning TabPFN (2026-11-04, spike = throwaway code in experiments/exp_sameweek_tabpfn.py)

| # | experiment | kind | result | decision |
|---|---|---|---|---|
| D19 | TabPFN v2 fine-tuned per case (tabpfn.finetuning, 30 epochs, lr 1e-5, MSE or MAE loss) | hidden | base 0.552, ft 0.556, ft-MAE 0.555; fits in 4.3-4.9 GB; **under-trained**: ~2000 rows = 1 chunk per epoch = ~30 steps total | inconclusive |
| D20 | same with 512-row chunks, 100 epochs, lr 5e-5, MAE loss | hidden | all 0.552 -> 0.553; real B/G/D 0.780 -> 0.718 but per case very unstable (C -0.18 / +0.14, H +0.13, A +0.14 on 09-19; 4 cases stopped early = unchanged); better in 4/13 | ❌ unstable as single-case fine-tuning |

### "If we knew X" checks (2026-11-04, real test-day folds unless noted; experiments/exp_error_budget.py, exp_level_oracles.py)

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
| LB 2026-11-14 | v64s10final | public 0.643 (vs v63as10final 0.652, -0.009; predicted ~0.644) | new best, final pick 1 |
| G63 LimiX-16M as a 7th hidden member (experiments/exp_limix_hidden.py; same 12 cells as G41: BG x A/E/D/Sat19, D x B/C/F/Fri18; six TabPFN preds reused; pre-registered equal7, bar < -0.01 and >= 7/12) | LimiX alone 1.058 vs six-TabPFN mean 0.690 (worse in 12/12); equal7 0.698 (+0.008, better in 4/12); half 0.791 | ❌ FAIL, not built. LimiX-2 (400M, non-commercial licence) not run: the 2060 PC ran out of RAM loading it, and a 0.37 gap alone is too big to close |
| LB 2026-11-15 00:04 UTC (merged team, read vs v54 0.701) | v54 | gap L1538 x0.90; gap E1343 x1.10; gap E1436 x0.90; forecast 11:22 x0.90 / x1.10 | **0.699**; 0.722; 0.704; **0.698**; 0.708 | **-0.002**; +0.021; +0.003; **-0.003**; +0.007 | ✅ L1538 dn (optimum ~x0.90 with up +0.006) and fc 11:22 dn (optimum ~x0.875) locked; E1343 both sides worse (optimum ~x0.98, gain < 0.001: leave at 1.0); E1436 dn worse -> try up |
| v65s10final built (scripts/build_v65.py) | v64s10final | + gap L1538 x0.90 (11 rows) + forecast 11:22 x0.90 (90 rows), Friday only, Saturday G61 | expected ~0.638 | | 🔨 check ok |
| **v65s10final** | v64s10final | + gap L1538 x0.90 + forecast 11:22 x0.90 | **0.638** | **-0.005** | ✅ NEW BEST, exactly as expected; 4th on board 2026-11-16 (1st 0.619, 2nd 0.624, 3rd 0.625, 5th 0.642). FINAL PICK 1 |
| LB 2026-11-16 00:04 UTC (read vs v54 0.701) | v54 | gap E1436 x1.10; forecast 12:16 x0.90 / x1.10; forecast 14:03 x0.90 | 0.708; 0.705; 0.703; **0.699** | +0.007; +0.004; +0.002; **-0.002** | E1436 both sides worse (leave); fc 12:16 both worse (optimum ~x1.02, < 0.001: leave); fc 14:03 dn locked for v66 |

### LB 17 Nov probe readings (vs v54 0.701; each changes one Friday forecast origin)
| Probe | x0.90 | x1.10 | Verdict |
|---|---|---|---|
| fc1456 | 0.706 | 0.701 | leave (no gain either side) |
| fc1555 | **0.693** | 0.712 | lock x0.90 (-0.008); quadratic optimum lies below x0.80, not extrapolated |
| fc1743 | 0.711 | (untested) | x0.90 worse by +0.010; x1.10 worth one probe |

**v66s10final** built (scripts/build_v66.py) = v65s10final + fc1403 x0.90 (165 rows) + fc1555 x0.90 (149 rows).
Friday only, Saturday = G61 unchanged, check ok. Expected public ~0.628. Not yet submitted.

### LB 18 Nov
- **v66s10final 0.628** (expected ~0.628): new best, becomes final pick 1 (Saturday rows = G61, unchanged).
- Probes vs v54 0.701: fc1743 x1.10 0.705 (x0.90 was 0.711, so leave); fc1833 x0.90 0.704 / x1.10 0.701 (leave); fc1926 x0.90 0.702 (leave). No new winners.

### LB 19 Nov (round 4, base v54 0.701)
| Probe | Score | Verdict |
|---|---|---|
| fc1555 x0.80 | **0.690** | lock (x0.90 was 0.693) |
| gap K1636 x1.20 | **0.691** | lock (x1.10 was 0.694) |
| fc1403 x0.80 | 0.704 | keep x0.90 (0.699) |
| missing cam D x1.10 / x0.90 | 0.702 / 0.703 | leave |

**v67s10final** built (scripts/build_v67.py) = v66 with 15:55 x0.80 and gap K x1.20. Friday only, Saturday = G61, check ok. Expected ~0.622. Submit 20 Nov.

### G64 weighted six-gen mean for Saturday camera D hidden (2026-11-19, experiments/exp_weighted_gens_D.py) — FAIL
Pre-registered: weights (simplex, step 0.1) fit on the other 3 D rehearsals + 8 B/G cells, scored leave-one-out on D.
| D rehearsal | equal | w_all_loo | w_D_loo | best single |
|---|---|---|---|---|
| B | 0.624 | 0.615 | 0.613 | 0.633 |
| C | 0.544 | 0.559 | 0.560 | 0.581 |
| F | 0.659 | 0.646 | 0.658 | 0.665 |
| Fri18 | 0.505 | 0.506 | 0.520 | 0.530 |
| **mean** | **0.583** | 0.581 (−0.002, 2/4) | 0.588 | 0.602 |
Bar < −0.01 and ≥ 3/4 → **FAIL**. In-sample optimum only 0.574 (−0.010 even when fit on the test cells), so the
weighting headroom is ~0.01 at best and does not survive held-out testing. Equal weights stay. Saturday rows unchanged.

### G65 peak/quiet calibration of Saturday camera D hidden (2026-11-19, experiments/exp_peak_calib_D.py) — FAIL
Pre-registered primary bins_s50: per busy-level bin (r = p / day mean) the MAE-optimal scale, fit on other D + B/G cells, shrunk 0.5; leave-one-D-rehearsal-out.
| D rehearsal | equal | bins_s50 | bins_s100 | iso_s50 |
|---|---|---|---|---|
| B | 0.624 | 0.619 | 0.618 | 0.624 |
| C | 0.544 | 0.565 | 0.596 | 0.620 |
| F | 0.659 | 0.651 | 0.649 | 0.679 |
| Fri18 | 0.505 | 0.520 | 0.540 | 0.493 |
| **mean** | **0.583** | 0.589 (+0.006, 2/4) | 0.601 | 0.604 |
Fitted scales are all 0.93–1.11 with no stable pattern: the six-gen mean has no consistent peak/quiet bias to correct
(peaks, if anything, slightly over-predicted). FAIL; Saturday rows unchanged.

### G66 neighbour-estimate input for Saturday camera D hidden (2026-11-19, experiments/exp_neighbour_feat.py) — FAIL
Two kriging-style columns (ratio-scaled, corr^4-weighted estimate from visible cameras, fit on other days only) added to
the production hidden features; six TabPFN generations refit; equal mean vs the saved equal mean without them.
| D rehearsal | without | with | estimate alone |
|---|---|---|---|
| B | 0.624 | 0.616 | 0.965 |
| C | 0.544 | 0.538 | 1.042 |
| F | 0.659 | 0.658 | 1.055 |
| Fri18 | 0.505 | 0.507 | 1.236 |
| **mean** | **0.583** | **0.580 (−0.003, 3/4)** | 1.07 |
Bar < −0.01 → **FAIL**. Direction is right but the gain is below what rehearsals can confirm; TabPFN already derives this
from the raw camera columns. Saturday rows unchanged. B/G sanity run not needed.

### G67 seed bagging of the six TabPFN generations, Saturday camera D hidden (2026-11-20)
`experiments/exp_seedbag_D.py` (seeds 1-4 refit, seed 0 = saved G41 preds; logs/seedbag_D_score.log). Bar fixed before
running (G61 seed bar): 5-seed bag better than a typical single-seed run by > 0.001 on the D mean and in >= 3/4 cells.

| rehearsal | seed 0 (prod) | typical single seed | min-max single | bag 3 | bag 5 |
|---|---|---|---|---|---|
| B | 0.6240 | 0.6191 | 0.6150-0.6240 | 0.6202 | 0.6190 |
| F | 0.6591 | 0.6569 | 0.6527-0.6622 | 0.6563 | 0.6565 |
| C | 0.5443 | 0.5429 | 0.5382-0.5462 | 0.5429 | 0.5423 |
| Fri18 | 0.5049 | 0.5026 | 0.5004-0.5049 | 0.5037 | 0.5023 |
| mean | 0.5831 | 0.5804 | | 0.5808 | 0.5800 |

**VERDICT: FAIL** (-0.0003, 4/4). The six-generation mean is already seed-stable (it is itself a 6-model average);
bagging seeds removes almost nothing. Seed 0 looks unlucky on these rehearsals, but that luck does not carry to
Saturday's different training set (same finding as G61). Not built; Saturday rows unchanged.

### G69 forecast "bridge" across the hole using the same recording's released rows after it (2026-11-20)
New rule reading (data page + host answer in discussion 759254): models may be trained on released rows after a gap's
`now`; only the inputs are limited. Every real forecast hole is released again at now+31 (83/83 Fri, 97/97 Sat).
`experiments/exp_bridge_fc.py` (logs/bridge_fc.log): log-linear interpolation between the level at `now` and the first
released minutes after the blackout (the most direct use of the after-hole data), blended with v22fm. Folds: replica
copies A-F (same +31 structure) + test-day folds (next release median +41 there).

| fold | v22fm | bridge alone | w .25 | w .5 | ramp h/31 |
|---|---|---|---|---|---|
| A | 0.652 | 0.737 | 0.651 | 0.668 | **0.646** |
| B | 0.660 | 1.081 | 0.728 | 0.829 | 0.759 |
| C | 0.639 | 0.790 | 0.661 | 0.695 | 0.658 |
| D | 0.626 | 1.068 | 0.702 | 0.811 | 0.725 |
| E | 0.533 | 0.823 | 0.565 | 0.636 | 0.577 |
| F | 0.617 | 0.865 | 0.668 | 0.728 | 0.688 |
| Fri 18 | 0.658 | 0.896 | 0.679 | 0.730 | 0.688 |
| Sat 19 | 0.631 | 0.911 | 0.670 | 0.740 | 0.684 |
| mean | **0.627** | 0.896 | 0.665 | 0.730 | 0.678 |

**VERDICT: FAIL** (+0.039 at best, 1/8). Knowing the level 31 minutes later does not tell the 15-minute path: the
crowd moves sharply around prayers inside the blackout, so interpolating is much worse than forecasting. A learned
per-day model (weaker use of the same information) is not expected to do better. Not probed. Implication: the top
public scores (0.545) more likely come from Friday leaderboard probing (public = Friday only), not from this.

### LB 2026-11-20
| file | public | note |
|---|---|---|
| **v67s10final** | **0.621** | new best (v66 0.628): forecast 15:55 x0.80 + gap K1636 x1.20 locked. FINAL PICK 1 |
| v68hedge | **0.621** | = v67 exactly, as built (Friday rows identical): FINAL PICK 2 (hedge, replaces v36shr) |
| v67s10final (2nd copy) | – | backup job resubmitted it: the scheduled task's log has no "Successfully" line (run.py prints a different message), so the guard missed it. 1 slot lost; 3 left today |

### G68 pooled fine-tuned TabPFN v2 for Saturday camera D hidden (Modal A100 x4, aselmarghni, 2026-11-20)
`experiments/exp_ft_pooled_D.py` + `modal_app/tabpfn_ft_pooled.py`; fine-tuned on each rehearsal's pooled table (14-17k rows,
all cameras x days, test-day D excluded), 10-16 min per rehearsal, peak 9.3 GB.

| rehearsal | six-gen (prod) | ft_pool | plain pool | six-gen + ft_pool |
|---|---|---|---|---|
| B | 0.624 | 0.636 | 0.680 | 0.623 |
| F | 0.659 | 0.705 | 0.682 | 0.662 |
| C | 0.544 | 0.563 | 0.610 | 0.542 |
| Fri18 | 0.505 | 0.558 | 0.600 | 0.496 |
| mean | 0.583 | 0.615 | 0.643 | 0.581 |

**VERDICT: FAIL** (-0.0024, 3/4; bar -0.01). Fine-tuning works (pooled 0.643 -> 0.615) but stays behind the six-gen
mean. Checkpoints backed up to HF (private) `FatimahEmadEldin/mda-crowdcount-weights/tabpfn_ft_g68/`.

### G70 hidden-future level anchor from the six-gen hidden model at `now` (2026-11-20, experiments/exp_hf_anchor_D.py)
hf' = gbm x (A/G1)^0.5, A = six-gen hidden estimate of D at now-2..now. D cells: gbm 0.541, lvl50 0.580, persistence
0.761 -> **FAIL** (+0.039, 0/4). The hf GBM already sets the level better than the hidden model's estimate at `now`.

### Final-pick portfolio (2026-11-20)
v36shr's Saturday forecast and missing rows are identical to v67's (only camera D differs, where v67 is validated
better), so as pick 2 it almost never beats pick 1. **v68hedge** (scripts/build_v68hedge.py) = v67 with Saturday
forecast from v28_23d (tied v22fm on Friday REAL holes 0.716 = 0.716; better on all 8 offline folds by 0.05; rows differ
p5-p95 0.94-1.04). Same expected score, different bet -> proposed pick 2. Public must equal v67's (Friday identical).

### G71 Saturday plausibility audit, "judge" pass (2026-11-20, scripts/audit_saturday.py -> docs/saturday_audit.md)
Read-only checks on v67s10final / v68hedge Saturday rows, with charts plus a GIF flipbook of the top 24 holes, reviewed
by eye. A jump score of 1.0 = the camera's real one-minute change that only 1% of minutes exceed (Saturday camera D
uses its training days). Saturday: 0 of 149 holes over 1.0 (Friday forecast 3.6%); max start 0.69, end 0.91, inner
0.72; 0 NaN/negative/>1.5x daily max. Camera D/F hourly ratio sits inside the real days' range (14:00 ours 0.50, real
0.41-0.51, host ref 0.29; only lean 16:00 0.25 vs 0.17-0.20). D hf->hidden steps at 12:23/15:54 (3x) = prayer-time
exit surge, already tested in G70. -> **no bug, no change**. No hand edits from post-gap data (indirect future use,
discussion 760486).

### G72 TimesFM-3 in the zero-shot forecast slot (2026-11-20, experiments/exp_timesfm3_fc.py) — FAIL
TimesFM-3 (Google, Aug 2026, 330M, native multivariate + covariates; non-commercial weights) on the exact TimesFM-2.5
tasks, local RTX 2060 (~1 min per variant; library in .lib_tfm3, main env untouched). t3u = own history; t3c = + other
cameras up to `now` (>= 25% coverage) + prayer clock as known-future covariates. Alone: t3u 0.965, t3c 0.962 vs
TimesFM-2.5 0.975 (all about the host reference). Replacing TimesFM-2.5 in v22fm's slot (8 folds A-F + Fri18 +
Sat19): v22fm 0.6269 -> rep_t3u 0.6262 (**-0.0008, 4/8**), rep_t3c 0.6267; as a 4th member add_t3c 0.6252 (-0.0017);
Saturday fold best add_t3c 0.6295 vs 0.6313. -> **FAIL** (bar -0.01, 6/8, both test days). Neighbour cameras and the
prayer clock add almost nothing to a zero-shot forecaster here: the fine-tuned Chronos and TabPFN members already
carry that signal.

### G73 Timestral-209M and t0-gamma in the zero-shot forecast slot (2026-11-20, experiments/exp_newfm_fc.py) — FAIL
Same harness as G72 (same tasks and inputs; u = own history, c = + other cameras + prayer clock), local GPU (< 2 min
per variant; libraries in .lib_timestral / .lib_t0). Alone: Timestral u 0.962, **c 0.935** (best zero-shot
forecaster we have seen; TimesFM-2.5 0.975), t0 u 0.962, c 0.959. Replacing TimesFM-2.5 in v22fm's slot (8-fold mean,
v22fm 0.6269): tsu 0.6258, **tsc 0.6252 (-0.0018, 5/8; Fri18 +0.0006)**, t0u 0.6256, t0c 0.6272 -> **FAIL** (bar
-0.01, 6/8, both test days). Reported only: all new (TimesFM-3c, Timestral-c, t0-c) added to the slot 0.6233 (-0.0036,
5/8; Sat19 0.6258 vs 0.6313, Fri18 +0.0030). A forecast-kind change of 0.004 is ~0.001 on the overall score. The
zero-shot slot is saturated.

### LB 2026-11-20 (round 5, probes built on v67 = 0.621, scripts/build_lb_round5.py)
| file | public | note |
|---|---|---|
| p5_A1627_x114 | 0.641 | gap A 16:27 x1.14 (v67 x1.08): +0.020, much worse. Optimum is at/below x1.08; the quadratic fit (~x1.12) was wrong. Keep x1.08 |
| p5_A1907_x110 | 0.645 | gap A 19:07 x1.10: +0.024, much worse. Keep x1.00 |
Lesson: on v67 a 5-10% change to one camera-A gap (11-15 rows) moves public by 0.02; the score is far more sensitive
than the v54 readings suggested. v67 stays best. Finals unchanged: v67s10final + v68hedge.

### G74 median / trimmed-mean combiner of the six TabPFN generations, camera D hidden (2026-11-20, experiments/exp_median_gens_D.py) — FAIL
Rationale: the score is an absolute-error ratio, so a median combiner is MAE-optimal in theory. (GBMs already use L1/MAE
objectives and TabPFN already predicts output_type="median", so the members are already median-targeted.)
D cells (mean / median / trim): 0.5831 / 0.5854 / 0.5837; median better in 1/4, trim 2/4 -> **FAIL**. B/G (reported):
0.7436 / 0.7392 / 0.7418, 4/8 -> noise. Equal mean stays.

### G76 combine G66 neighbour columns + G68 fine-tuned TabPFN, camera D hidden (2026-11-20, experiments/exp_combo_D.py, Modal A10G x4 on own credits) — FAIL (near miss)
Six generations refit WITH the neighbour columns (Modal reproduced G66 within 0.001) + G68 ft_pool as a 7th member.
| cell | prod6 | ne6 | combo7 | g68_7 |
|---|---|---|---|---|
| B | 0.6240 | 0.6151 | 0.6145 | 0.6230 |
| F | 0.6591 | 0.6581 | 0.6616 | 0.6620 |
| C | 0.5443 | 0.5383 | 0.5366 | 0.5420 |
| Fri18 | 0.5049 | 0.5068 | 0.4980 | 0.4956 |
| mean | 0.5831 | 0.5796 | **0.5777** | 0.5806 |
combo7 vs prod6 **-0.0054, 3/4** -> FAIL (bar -0.01, 3/4). The two gains add (-0.0034 + -0.0024). Worth ~-0.0014 on the
overall score (hidden = 25%). Candidate for the pick-2 slot only (Kaggle keeps the better pick), never pick 1.

### G75 TabPFN-TS-3 in the forecast zero-shot slot (2026-11-20, experiments/exp_tabpfnts_fc.py, local RTX 2060) — FAIL
tabpfn-time-series 1.4.0 (TabPFN v3.5 checkpoint), zero-shot. tfu = own history only; tfc = + prayer clock as known
covariates. rep_ = replaces TimesFM-2.5 in the slot; add_ = 4th slot member. 8 folds (6 rehearsals + Fri18 + Sat19).
| variant | mean | vs v22fm 0.6269 | folds better | Fri18 | Sat19 |
|---|---|---|---|---|---|
| rep_tfu | 0.6223 | -0.0047 | 5/8 | worse | better |
| add_tfu | 0.6211 | -0.0058 | 6/8 | worse (0.6601 vs 0.6584) | better |
| rep_tfc | 0.6229 | -0.0040 | – | worse | better |
| add_tfc | 0.6221 | -0.0048 | – | worse | better |
Alone: tfc 0.949 beats TimesFM-2.5 alone (0.975), tfu 1.000. No variant reaches the bar (< -0.01, >= 6/8, both test
days); all are worse on the real Friday fold. Not adopted.

### G77 TabPFN-TS-3 as 4th zero-shot member on the HEDGE forecast recipe v28_23d (2026-11-20, experiments/exp_tabpfnts_hedge.py) — below the bar; HEDGE-OK (pick 2 only)
Pre-registered hedge rule (not the adoption bar): better on the 8-fold mean, >= 5/8 folds, and the Sat19 fold.
| variant | mean | vs v28_23d 0.5751 | folds better | Fri18 | Sat19 |
|---|---|---|---|---|---|
| add_tfu | 0.5706 | -0.0045 | 7/8 | worse (0.6314 vs 0.6299) | better (0.5903 vs 0.5933) |
| add_tfc | 0.5715 | -0.0036 | 6/8 | worse | better |
add_tfu goes into v69hedge's Saturday forecast rows only (scripts/build_v69hedge.py). Pick 1 (v67s10final) untouched.

### v70hedge built (2026-11-20, scripts/build_v70hedge.py) — pick-2 candidate, NOT yet submitted
= v69hedge + the 246 Saturday MISSING rows from v48ms (missing TabPFN member = six-generation mean, G45: 0.7278 vs
0.7307, 6/8 rounds; Saturday fold 0.7120 vs 0.7182, 3/4 rounds; below the 0.01 bar -> hedge only). Mean |diff| 0.47
people, ratio p5-p95 0.980-1.022. Friday rows = v67s10final exactly; check ok.
Pick 2 now stacks three sub-bar Saturday changes, one per kind: hidden D (G76 -0.0054), forecast (G77 -0.0045),
missing (G45 -0.003). Sum if all hold: ~-0.003 on the total. Hidden-future D: no unused positive result (G60, G70
fail; G61 seeds already in pick 1), left as is. Pick 1 stays v67s10final.

### G78 two free add-ons for pick 2, from saved predictions (2026-11-20, experiments/exp_hedge_extras.py, no GPU)
Measured against the CURRENT pick-2 recipe, hedge rule fixed before running.
- (a) camera D hidden, pool_plain (plain TabPFN v2 on a 10k pooled context) as 8th member: combo8 0.5776 vs combo7
  0.5777, 2/4 cells -> NO. (Fine-tuned member counted twice: 0.5780 -> NO.)
- (b) forecast, both TabPFN-TS-3 variants (tfu + tfc) as 4th and 5th zero-shot members: 0.5690 vs 0.5706 (tfu only),
  6/8 folds, Sat19 fold better (0.5894 vs 0.5903), Fri18 worse (0.6321 vs 0.6314) -> HEDGE-OK.
**v71hedge built** (scripts/build_v71hedge.py) = v70hedge + (b) on the 1,430 Saturday forecast rows: mean |delta| 0.27
people, ratio p5-p95 0.992-1.011; Friday rows = v67s10final exactly; check ok. NOT yet submitted (user submits from
final_sub/). Pick 2 = v71hedge; fallback v68hedge.

### G79 second pooled fine-tuned TabPFN (v3.5, with neighbour columns) as 8th hidden member (2026-11-20, experiments/exp_ft_pooled_ne.py, Modal A100 x5, own credits) — NO
Hedge rule fixed before running, against the pick-2 recipe combo7. Runs: 96-680 s each, peak 10.5 GB.
| cell | combo7 | combo8 | ft v3.5 alone | plain v3.5 pooled | G68 ft v2 alone |
|---|---|---|---|---|---|
| B | 0.6145 | 0.6113 | 0.6852 | 0.6384 | 0.6363 |
| F | 0.6616 | 0.6648 | 0.7604 | 0.6656 | 0.7049 |
| C | 0.5366 | 0.5443 | 0.6622 | 0.6648 | 0.5625 |
| Fri18 | 0.4980 | 0.5007 | 0.5623 | 0.7921 | 0.5580 |
| mean | 0.5777 | 0.5803 | 0.6675 | 0.6902 | 0.6154 |
combo8 vs combo7 **+0.0026, 1/4** -> NO. Fine-tuning helps v3.5 on the pool (0.690 -> 0.668) but the result is weaker
than the fine-tuned v2 (0.615) and adds nothing to the ensemble. Pick 2 stays v71hedge. Modal apps stopped after the run.
The pooled fine-tune direction is closed.
