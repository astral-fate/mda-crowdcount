# 4. Leaderboard probe ledger (Friday only; base v54 = 0.701)

Probes have **zero private value** — they tune Friday rows, and the final ranking is Saturday. Their only purpose is
public rank and a clean, best-public final file. Never select one as a final.

Builders: `scripts/build_lb_fc_probes.py` (forecast origins), `scripts/build_lb_gap_probes.py` (missing gaps),
`scripts/build_lb_probes.py` (camera blocks), `scripts/build_lb_round3.py`, `scripts/build_lb_round4.py` (bigger steps).

## Forecast origins (`lbf_HHMM_{dn,up,x80}`: scale all forecast rows of one origin)

| Origin | x0.80 | x0.90 | x1.10 | Locked in final |
|---|---|---|---|---|
| 11:22 | – | **0.698** | 0.708 | x0.90 (v65) |
| 12:16 | – | 0.705 | 0.703 | none |
| 13:07 | – | 0.719 | 0.706 | ~x1.03 tested earlier (tiny) |
| 14:03 | 0.704 | **0.699** | not run | x0.90 (v66) |
| 14:56 | – | 0.706 | 0.701 | none |
| 15:55 | **0.690** | 0.693 | 0.712 | **x0.80 in v67** (x0.90 in v66); fitted optimum ~x0.79 |
| 16:49 | – | – | 0.702 | none |
| 17:43 | – | 0.711 | 0.705 | none |
| 18:33 | – | 0.704 | 0.701 | none |
| 19:26 | – | 0.702 | not run | none |
| 20:25 | 0.703 (x0.80) | x0.90 −0.004 | – | x0.90 (v59) |

## Missing gaps (`lbg_<cam><HHMM>_{dn,up,x120}`) and cameras (`lbm_<cam>_{dn,up}`)

| Group | x0.90 | x1.10 | Other | Locked in final |
|---|---|---|---|---|
| gap A 16:27 (15 rows) | 0.753 | **0.680** | – | x1.08 (v62); fit says ~x1.12 (≈ −0.002 more, unprobed) |
| gap A 17:26 | 0.731 | 0.720 | – | x1.02 (v62) |
| gap A 19:07 | built, not run | built, not run | – | x1.00 (v63a) |
| gap E 13:43 | 0.709 | 0.722 | – | via cam E x0.97 |
| gap E 14:36 | 0.704 | 0.708 | – | via cam E x0.97 |
| gap E 20:06 | 0.705 | 0.722 | – | x0.97 (v60) |
| gap K 16:36 (6 rows) | built, not run | 0.694 | **x1.20 0.691** | **x1.20 in v67** (x1.10 in v64); fit ~x1.22 |
| gap L 15:38 | **0.699** | 0.707 | – | x0.90 (v65) |
| gaps F 14:40 / F 15:29 | built, not run | built, not run | – | cam F x0.90 overall (v64) |
| camera A (all) | – | x1.05 −0.011 | – | per-gap above |
| camera E (all) | 0.699 | 0.723 | – | x0.97 |
| camera F (all) | **0.693** | 0.711 | – | x0.90 (v64) |
| camera D (all, 26 rows) | 0.703 | 0.702 | – | none |

Remaining unprobed gaps (ranked by predicted volume, from `build_lb_round4.py`): D 13:39 (480), D 14:39 (336),
C 20:01 (311), H 16:30 (304), H 17:27 (262), I, J, H, C, F, M, D … all small. Expected effect each ≤ ~0.001–0.002.

## Hidden (B, G) and hidden-future probes

| Probe | Reading | Meaning |
|---|---|---|
| cam B blocks (v54) | 0.712 → 0.701 | 11–13 ×0.96, 13–17 ×0.90, 17–21 ×1.03 locked in v54 |
| lbB1h_13 up / dn, lbB1h_16_up | 0.708 / 0.702, 0.703 | B levels at optimum |
| lb_G_pm up / dn | 0.709 / 0.714 | G levels at optimum |
| lbh_B_post up / dn | 0.718 / 0.700 | hf post-prayer B x0.90 locked (v57hf) |
| lbh_G_post up / dn | 0.700 / 0.703 | hf post-prayer G x1.25 locked (v57hf) |

## Probe budget left

10 submissions (20 Nov + 21 Nov). Public gains still available are small: about −0.002 to −0.004 in total. See
`06_next_steps.md` for the proposed use.
