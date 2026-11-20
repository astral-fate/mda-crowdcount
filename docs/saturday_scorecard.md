# Saturday scorecard (the private board)

Written 2026-11-15. The final ranking uses **only Saturday 19 Sep**. The public board scores only Friday 18 Sep, so it
cannot show anything about Saturday. Every Saturday decision below was made **offline, on rehearsals**: older days where
we hide the data ourselves, in the same pattern as the real holes, and score our predictions.

**Final file:** `submissions/v64s10final.csv` (public 0.643). Its Saturday rows are the ones described here.
**Hedge final:** `submissions/v68hedge.csv` (2026-11-20): v67 with the Saturday forecast from the v28_23d recipe (tied on Friday real holes).
**Estimated Saturday score:** about **0.64–0.66**. This is an estimate from rehearsals, not a measured number.

## How a change gets into the Saturday rows

1. Write the test and its pass bar **before** running it.
2. Run it on the rehearsals: 4 to 13 cases, depending on the hole kind.
3. The usual bar: better by **more than 0.01** on the mean, and better in **most** cases.
   - Rehearsals cannot tell apart gains below about 0.005, and a small "win" is often luck.
   - Exception: extra model seeds can't hurt on average (they only reduce randomness), so for those the bar is just
     "better than a typical run".
4. If it passes, it is built with the exact production code and checked against the production output.

## Per hole kind: what Saturday uses and why

| Hole kind | Saturday model | Evidence | Status |
|---|---|---|---|
| **Forecast** (predict the next minutes after "now") | Blend: GBM 0.10, fine-tuned Chronos-2 0.125, zero-shot models (Chronos-2, TimesFM-2.5, Moirai-2) 0.375, TabPFN v2 0.40 | Best blend on real Friday holes (0.716). A Saturday-only TabPFN-heavy recipe won every rehearsal but scored worst on real Friday holes, so it was withdrawn | Settled |
| **Missing** (gaps inside a camera's own data) | GBM 0.4 + TabPFN 0.4 + Chronos gap filler 0.2, trained on simulated gaps from the test day itself | Offline 0.707 matched the real Friday holes exactly; same-day training 0.914 → 0.836 | Near its floor |
| **Hidden** (camera D blanked, other cameras visible) | Mean of six TabPFN versions + the Rawdah 20-minute visit-slot rhythm | Six versions: 0.604 → 0.583, better in 3 of 4. Slot rhythm: about −0.003, and camera D is the only camera where the rhythm is clearly above noise | **Improved twice** |
| **Hidden-future** (camera D after "now", no live camera data) | GBM alone, now averaged over 10 LightGBM + 3 CatBoost seeds | GBM alone beat the blend on all 4 camera D rehearsals; extra seeds −0.004, better in 3 of 4 | **Improved twice** |

## Saturday changes since the start of the competition

| Change | Rows touched | Rehearsal result |
|---|---|---|
| Prayer-time features | all | public −0.076 (both days) |
| Training on the other test day + TabPFN | all | public −0.058 (both days) |
| Cameras I–M as inputs | hidden | public −0.024 (both days) |
| Camera D hidden-future = GBM alone (v31sat) | D hidden-future | better on all 4 D rehearsals |
| Camera D hidden = six TabPFN versions (v43gsat) | D hidden | 0.604 → 0.583 |
| Rawdah slot rhythm for camera D hidden (v56slot) | 284 rows | about −0.003 |
| 10 + 3 seeds for camera D hidden-future (G61) | 162 rows | −0.004, 3 of 4 better |

## Tested and rejected for Saturday (selection, of ~220 ideas)

| Idea | Result |
|---|---|
| Bigger or other backbones: TiRex, Moirai-2, multivariate Chronos fine-tuned; 7 zero-shot models | worse than fine-tuned Chronos + TabPFN |
| Longer context (600 minutes, other day repeated 3×, all days pooled) | worse |
| LimiX-16M as a 7th hidden member (G63, 2026-11-15) | 0.690 → 0.698, better in 4 of 12: fail |
| TabICLv2, fine-tuned TabPFN | worse / unstable |
| Chronos fine-tuned on outside people-count data (G51) | 0.994 → 1.038, worse |
| Synthetic level noise (G26) | 0.83 → 1.2–1.5, much worse |
| Shrinking camera D toward the host reference (G23) | worse on 3 of 4 |
| Slot rhythm for D hidden-future (G60), cameras B/G (G56) | fail |
| More seeds for the missing GBM (G62) | −0.0006, fail |
| Transferring Friday board corrections to Saturday (G49, G53, G59) | no consistent bias to transfer |

## Why there is no further Saturday gain to make

- **The remaining error is the crowd's shape around each prayer on that particular Saturday.** Even knowing each
  camera's true total for the day would only move the hidden score 0.884 → 0.859. Nothing in the data tells us that
  shape in advance.
- **Every validated idea is already in the file.** What's left either failed its bar or is too small for rehearsals to
  measure.
- **Public probes cannot help Saturday.** They only change Friday rows. We use them for the public rank, and they keep
  the Saturday rows unchanged.

## Final picks (select on Kaggle before Sat 21 Nov 23:59 Madinah)

1. **v67s10final** (public 0.621).
2. **v68hedge** (public 0.621): same as v67 except the Saturday forecast recipe (v28_23d), a different bet with equal expected score.
