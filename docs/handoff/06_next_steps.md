# 6. Next steps to the deadline (Sat 21 Nov 23:59 Madinah = 20:59 UTC)

## 1. Day-by-day plan

| When (Madinah) | Slots | Do |
|---|---|---|
| **Fri 20 Nov, after 03:00** | 5 | Ask the user, then submit **v67s10final** (expected ~0.622). Optional probes for the other 4 (below). Log results. |
| Fri 20 Nov, day | – | If any probe wins, build **v68s10final** = v67 + the winner (copy `scripts/build_v67.py`). |
| **Sat 21 Nov, after 03:00** | 5 | Submit v68s10final if built (else nothing is needed). |
| **Sat 21 Nov, before 23:59** | – | **User selects 2 finals on Kaggle:** best `s10final` + **v36shr**. Confirm with a screenshot or by asking. |

## 2. Optional probes for the spare slots (public rank only)

All on v54 base, built with `scripts/build_lb_round4.py`'s `emit()` pattern. Expected gains are small.

| Probe | Why | Expected |
|---|---|---|
| gap A 16:27 x1.15 | readings x0.90 +0.052 / x1.10 −0.021 → fitted optimum ~x1.12; v62 locked x1.08 | ≈ −0.002 vs current |
| forecast 19:26 x1.10 (`lbf_1926_up`, built) | x0.90 read +0.001 | ±0.001 |
| forecast 14:03 x1.10 (`lbf_1403_up`, built) | completes the pair; x0.80 was worse than x0.90 so x0.90 is near optimal | ~0 |
| gap A 19:07 up/dn (`lbg_A1907_*`, built) | never read; locked at x1.00 by inference | ±0.002 |
| gaps F 14:40 / F 15:29 (`lbg_F*`, built) | camera F is at x0.90 overall; per-gap may differ | ±0.002 |

Note: F and A1907 probes were built on v54, whose F rows are x1.00 and A1907 rows x1.05 — read them against 0.701
and convert to the final's scale before locking.

It is fine to leave slots unused: the public board does not decide the ranking.

## 3. Saturday (private) work — only if the user asks

Nothing known passes the bar. Ideas not yet tried, each needs a pre-registered rehearsal test (bar in `05_…md`):
- ~~Weighted six-gen TabPFN mean for camera D~~ — run as G64 on 2026-11-19: FAIL.
- Saturday forecast: per-origin blend weights by time of day — previous weight tweaks all failed; low prior.
- More Saturday hf GBM seeds beyond 10+3 — variance only, gain ≤ 0.001.
Each costs 1–3 h on the local GPU. With < 3 days left, the user should choose; the default is **no Saturday change**.

## 4. After the deadline

- Read the private board; compare v66/v67 vs v36shr private scores; log in `docs/ablation_log.md`.
- Write a short lessons note (what transferred from rehearsals to Saturday, what didn't).
