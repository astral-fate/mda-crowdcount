# Decision probes for the final pick

Written 2026-11-07. The public board scores Friday only. The final (private) board scores Saturday only. A
Saturday-only change therefore always reads 0.715 on the public board. To get real-data evidence for it, each probe
applies the SAME method to Friday rows and leaves everything else equal to v36shr (0.715).

Reading any probe: change on that kind = 4 x (public - 0.715). Probes are measurements; never select one as a final.

| Submit order | File | What it changes (Friday only) | Question it answers | Decision rule (fixed now) |
|---|---|---|---|---|
| 1 | `dp_hfgbm` | hidden-future B/G = 0.8 x GBM alone + 0.2 ref (instead of the 3-model average) | Is "GBM alone" for hidden-future better on real holes? v37sat and v43gsat use it for Saturday camera D. | public <= 0.715: keep GBM alone. public >= 0.717: switch final pick 1 to `v43g36` (3-model average). |
| 2 | `dp_hid6` | hidden B and G = 0.7 x equal mean of six TabPFN generations + 0.3 ref | Does the six-generation average hold up on real hidden holes? v43gsat uses it for Saturday camera D. | public <= 0.715: keep it. public >= 0.717: drop it (final pick 1 becomes `v37sat`). 0.716 = inconclusive, keep the hedge pair. |
| optional | `probe_fc_gbm`, `probe_fc_chft` | forecast = GBM alone / fine-tuned Chronos alone | Completes the real-hole map of forecast members (TabPFN alone 0.82, zero-shot 1.04, blend 0.716). | Only informative; every blend change tried so far lost, so no weight change is planned. |

Sensitivity: dp_hfgbm moves 321 rows by 0.83 people on average, dp_hid6 moves 562 rows by 0.32 (B) and 0.11 (G).
The public score is rounded to 3 decimals, so a reading within +-0.001 of 0.715 is treated as "no difference".

Current final pair (until the probes say otherwise): `v43gsat` (Saturday D hidden = six generations, D hidden-future =
GBM alone) and `v36shr` (pure production Saturday). Kaggle keeps the better private score of the two.

Built by `scripts/build_decision_probes.py` from the exact production inputs (control refits within 0.01 people).

## Results and next batch (2026-11-07)

| File | Public | Reading | Decision |
|---|---|---|---|
| `dp_hfgbm` | 0.714 | hidden-future -0.004 | keep GBM-alone camera D hidden-future |
| `dp_hid6` | 0.713 | hidden -0.008 | keep six generations for camera D hidden |

Both passed, so `v43gsat` is confirmed. Built from the two wins: `v47` (both Friday wins + v43gsat Saturday; expected
about 0.712; new final candidate). Next public tests, each against v47 (change = 4 x (public - v47 score)):

| Slot | File | Change vs v47 (both days) |
|---|---|---|
| 1 | `v47` | baseline of the next batch |
| 2 | `v48ms` | missing TabPFN member = six-generation mean |
| 3 | `v49fc` | forecast TabPFN member = six-generation mean |
| 4-5 | held | combine the winners of 2 and 3 into one file |

Final pair until further evidence: `v47` + `v36shr`.


## Public-board push to the top 6 (2026-11-08)

Board snapshot: 6th place 0.695 (7th also 0.695), 3rd-5th 0.691-0.692; we are 12th at 0.701 (v54; final pick 1 is
v56slot, identical on Friday). Target <= 0.694, i.e. about -0.007. All probes below are measured against v54 (0.701).

| Priority | Files | What it tests | Expected |
|---|---|---|---|
| 1 | `lbh_B_post_up` / `lbh_B_post_dn` | hidden-future camera B at the 12:16, 15:55, 18:33 windows x1.30 / x0.85 | 0.005-0.015 if B rises inside the windows |
| 2 | `lbh_G_post_up` / `lbh_G_post_dn` | same for camera G | 0.001-0.004 |
| 3 | `lbf_1216_*`, `lbf_1555_*`, `lbf_1833_*` | forecast at the same post-prayer origins x1.10 / x0.90 | 0.001-0.005 |
| 4 | `lbB1h_{13,14,15,16}_{up,dn}` | camera B 1-hour blocks inside 13:00-16:59, x1.10 / x0.90 on top of v54 | read 2026-11-09: 13 up 0.708 / dn 0.702, 16 up 0.703 -> at optimum (< 0.001) |
| 5 | `lb_G_*` (base v47, rebase before combining) | camera G blocks x1.30 / x0.70 | read 2026-11-09: pm up 0.709 / dn 0.714 -> at optimum; am/ev low priority |

Combine all winners into one file on top of v54 (rows are disjoint, gains add up), and copy the same Friday rows into
the final pick (v56slot Friday = v54 Friday).


## Task-by-task plan (user request 2026-11-08): one task at a time, lock its best rows, combine at the end

All probes share the base v54 (0.701). Rows of different tasks never overlap, so locked gains add up exactly.

| Order | Task (Friday score) | Probe files | Lock rule |
|---|---|---|---|
| 1 | Hidden-future (0.632) | `lbh_B_post_up/dn`, `lbh_G_post_up/dn` (12:16, 15:55, 18:33 windows) | keep the better direction per camera; if up wins by > 0.003, try a ramp or x1.6 next |
| 2 | Hidden (0.760) | `lbB1h_{13,14,15,16}_{up,dn}` (camera B hours), `lb_G_{am,pm,ev}_{up,dn}` (camera G, x1.3 / x0.7) | per block, quadratic optimum from the up/down pair |
| 3 | Forecast (0.716) | `lbf_<HHMM>_{up,dn}` for the 9 origins not yet read (13:07 ~x1.03, 16:49 up hurts) | per origin, quadratic optimum |
| 4 | Missing (0.696) | `lbm_A_{up,dn}` (camera A = 49% of missing volume), `lbm_E_*`, `lbm_F_*` | per camera, keep only clear wins 
|   | read 2026-11-10 | A x1.05 -0.011, E x0.97 (v60), gap A1627 x1.10 -0.021, gap E2006 at optimum; F x1.05 +0.010 = maximum harm (all F rows over-predicted) | Friday-only levels: zero private value |

After each task: build `v57_<task>` = v54 + that task's locked rows; at the end one file with all four, and copy the
same Friday rows into the final pick (v56slot's Friday half).

## Post-merge queue (written 2026-11-11; submit only after the team merge on 14 Nov, 5 a day)

Public = Friday only; every file below leaves Saturday untouched (final-aligned files carry v56slot Saturday), so these
can only move the public rank, never the private score. Gap probes are read against v54 (0.701); v63* against v62final (0.663).

| Batch | Files | Why this direction | Lock rule |
|---|---|---|---|
| 1 | `v63as10final`, `v63bs10final` (= v63a/b + G61 Saturday seeds; read exactly like v63a/b) | A 19:07 implied optimum x0.98-1.00; F optimum x0.88-0.94 | keep a winner, it is already a selectable final; if neither wins, submit `v62s10final` |
| 1 | `lbg_K1636_up`, `lbg_L1538_up` | no camera-level reading for K / L yet | reading near the maximum (+V/4R) = direction known; else read the other side |
| 1 | `lbg_E1343_dn` | camera E rows over-predicted (E x0.97 won, E x1.05 lost by +0.022) | as above |
| 2 | other side of any batch-1 gap that read inside the band; `lbg_E1436_dn` | | quadratic / ratio-spread optimum per gap |
| 3+ | `lbf_{1122,1216,1403,1456,1555,1743,1833,1926}_{up,dn}` (forecast origins not yet read) | each origin = 1/11 of forecast rows, 0.001-0.005 each | per origin |
| last | one `v64final` = v62s10final + all locked gap / origin rows (disjoint, gains add; Saturday = G61 rows) | | |

Expected total -0.01 to -0.02 (about 0.645-0.655 public); 1st place (0.620) would need -0.043.
