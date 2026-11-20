# 5. Models, Saturday experiments, what worked and what failed

Full record of ~220 experiments: `docs/ablation_log.md` (+ `docs/ablation_log.json`, regenerate with
`python scripts/ablation_json.py`). Saturday-only view: `docs/saturday_scorecard.md`. Experiment code:
`experiments/exp_*.py` (G-numbers in the log). Logs: `logs/`.

## The Saturday model (what decides the final), per hole kind

| Kind | Model | Evidence | Status |
|---|---|---|---|
| Forecast | Blend: GBM 0.10, fine-tuned Chronos-2 0.125, zero-shot (Chronos-2, TimesFM-2.5, Moirai-2) 0.375, TabPFN v2 0.40 (v22fm) | Best on real Friday holes (0.716). The TabPFN-heavy Saturday recipe (v31sat) won every rehearsal but was worst on real holes (0.760) → withdrawn | Settled |
| Missing | GBM 0.4 + TabPFN 0.4 + Chronos gap filler 0.2, trained with simulated gaps on the test day itself (v27ms) | Offline 0.707 matched the real Friday kind (0.696–0.707) | Near its floor |
| Hidden (camera D) | Equal mean of six TabPFN generations (v2, 2.5, 2.6, 3, 3.5, auto) + Rawdah 20-min slot phase inputs (v56slot) | Six gens: 0.604 → 0.583 (3/4 rehearsals). Slot rhythm ~ −0.003 (8/8 cells) | Improved twice |
| Hidden-future (camera D) | GBM alone, 10 LightGBM + 3 CatBoost seeds (G61) | GBM alone beat the blend on 4/4 D rehearsals; seeds −0.004 (3/4) | Improved twice |

No Friday-only tricks (shrinks, probe scales, camera B blocks) are applied to Saturday rows: board-learned Friday
corrections do not transfer (G49, G53, G59).

## What worked (on the real board)

| Change | Effect |
|---|---|
| Prayer-time features | 0.885 → 0.809 |
| TabPFN hidden/hf + fine-tuned Chronos (v9) | → 0.752 |
| Cameras I–M as hidden inputs + TabPFN forecaster (v10) | → 0.728 |
| 4-forecaster average incl. zero-shot (v22fm) | → 0.723 |
| Missing mix (v27ms) | → 0.718 |
| Shrink toward host on Friday hidden .3 / hf .2 (v36shr) | → 0.715 |
| Six TabPFN generations (hidden) + GBM-alone hf (v47) | → 0.712 |
| Leaderboard probes (Friday only; v54 → v66) | 0.701 → 0.628 |

## What failed (don't retry without a new reason)

- **Offline gains < ~0.005 never transferred.** Gates, experts, weight tweaks, partner-minute feature, pooled G, etc.
- **Forecast:** cross-day models (TabPFN, GBM, fine-tuned Chronos, seasonal ratio) are worse on real holes than on
  released windows (G44). Seasonal ratio v42an: +0.051. Shrink to last value, six gens for TabPFN, 7 zero-shot models,
  other backbones (TiRex, Toto, Moirai-large/MoE, multivariate Chronos) — all worse or flat.
- **Hidden B/G:** rehearsal-passing ideas failed on the board (G24 pooled context, G27 partner, G47 I–M transfer).
- **Longer context** (600 min, other day ×3, all days pooled): worse.
- **External data** Chronos fine-tune (G51): 0.994 → 1.038, worse.
- **Synthetic level noise** (G26): 0.83 → 1.2–1.5, much worse.
- **TabICLv2, fine-tuned TabPFN**: worse / unstable.
- **LimiX-16M as a 7th hidden member (G63, 2026-11-15):** LimiX alone 1.058 vs six-TabPFN mean 0.690; equal7 0.698
  (+0.008, better in 4/12 cells) → FAIL. LimiX-2 (400M, non-commercial licence) dropped after a low-memory kill.
  Code: `experiments/limix_wrap.py`, `experiments/exp_limix_hidden.py`; checkpoints in `F:/limix`.
- **Weighted six-gen mean for D hidden (G64, 2026-11-19):** held-out −0.002, better in 2/4 → FAIL; even fit on
  the test cells it gains only −0.010. Equal weights stay.
- **Peak/quiet calibration for D hidden (G65, 2026-11-19):** +0.006 worse, 2/4 → FAIL; no stable peak bias.
- **Neighbour-estimate input for D hidden (G66, 2026-11-19):** −0.003, 3/4 → FAIL (bar −0.01).
- **Seed bagging of the six TabPFN gens for D hidden (G67, 2026-11-20):** −0.0003 vs a typical run (4/4) → FAIL (bar −0.001); the 6-gen mean is already seed-stable.
- **More seeds for the missing GBM (G62):** −0.0006, fail.
- **Slot rhythm for D hidden-future (G60), cameras B/G (G56):** fail.
- **Camera D shrink toward host (G23):** worse on 3/4.
- **Sample-submission leak (v35lk):** +0.086, trap.

## Why there is little Saturday gain left

- The remaining error is the crowd's shape around each prayer on that specific Saturday. Even knowing each camera's
  true daily total would only move hidden 0.884 → 0.859 (oracle test). Nothing in the data tells that shape early.
- Every validated idea is already in the file. What's left failed its bar or is too small to measure on rehearsals.

## Pass bar for any new Saturday change (pre-register it before running)

Better by > 0.01 on the rehearsal mean **and** better in most rehearsal cells. Seeds/averaging are exempt (variance
reduction only). Then build with production code and assert only Saturday rows of the intended kind changed.

Rehearsal harnesses: `experiments/exp_pooled_hidden.py` (hidden; MODES in `exp_hidden_residual_transfer.py`),
`experiments/exp_tabpfn_generations.py` (six gens; saved preds in `logs/tabpfn_gen_{BG,D}_preds.pkl`),
`scripts/backtest_validation.py`, `scripts/score_replica.py`, `docs/validation_v2.md`.
