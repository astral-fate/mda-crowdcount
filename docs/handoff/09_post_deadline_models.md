# Resume here after the November 22 modeling runs

Use `submissions/clean_absolute_window.csv` for the next clean forecast comparison. It starts from the v71 hedge lineage, uses the ridge candidate outside the eligible Saturday forecast windows, and replaces the multiplier inside them. Its leaderboard score is unknown. The separate `late_absolute_window.csv` inherits leaderboard-calibrated predictions and belongs in the probe analysis. The official selection predates these runs.

## Held-out evidence

Lower scores are better. For each mask and hole type, divide total absolute error by total host-reference absolute error. Average masks within source day before averaging days. Forecasts cover eight masks on four days. Camera D covers four masks on three days because B and F share September 12. Treat these rehearsals as development evidence.

| Comparison | Normalized result | Decision |
|---|---:|---|
| Forecast ridge → absolute-error multiplier → two horizons | 0.580345 → 0.552834 → 0.550841 | Keep the single multiplier as main result. The split improved seven masks but adds little. |
| One-minute timing shift selected on inner held-out days | 0.552834 → 0.555992 | Drop. Rising periods worsened. Raw MAE rose from 16.97 to 17.08 people. |
| Shrink multiplier when models disagree | 0.552834 → 0.552834 | All folds kept full strength. |
| Hidden D, 20% adjusted historical profile with cached model | 0.625284 → 0.639210 | Drop for normalized score. Full six-generation blend still unverified. |
| Hidden-future D, same blend with refitted G61 | 0.569778 → 0.583957 | Keep G61. Its four baseline scores reproduce the prior rehearsal. |
| Pooled masked-camera GBM, D training weight 1 or 3 | Weighted variant lost to saved single TabPFN on all four masks | Drop. |
| PeMS04 external rehearsal | Updating the profile reduced hidden MAE 40.18 → 35.40 and hidden-future MAE 40.18 → 35.13 | The same update worsened ordinary forecasts and gaps. This tests a fixed rule on traffic sensors. |

## Reproduce from the repository root

Restore the competition train, test and recording CSVs under `data/raw/` and the matching replica layouts under `data/replica/{A,B,C,D,E,F}/raw/`. The repo's replica builders are in `scripts/`. Download the trusted private bank from `FatimahEmadEldin/mda-crowdcount-weights` at `data/cache/bank_v2.pkl` into that same relative path. Use the repository Python environment with NumPy, pandas, PyArrow, SciPy, scikit-learn, LightGBM and CatBoost.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python experiments/exp_window_hedge_replay.py
python experiments/exp_clean_horizon_window.py
python experiments/exp_profile_timing_gate.py
python experiments/exp_masked_d_cpu.py
curl -fL https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/PEMS04/PEMS04.npz -o /tmp/pems04.npz
python experiments/exp_external_sensor_masks.py /tmp/pems04.npz
```

Check `logs/clean_horizon_window.csv` for the forecast ablation, `logs/profile_timing_gate.csv` for per-mask normalized score and raw MAE by trend, and `logs/masked_d_cpu.csv` and `logs/external_sensor_masks.csv` for the other comparisons. The probe CSVs, generators and score records live under `logs/post_deadline_nov22/`. Keep their leaderboard measurements separate from held-out model comparisons in the paper.

## Next session

Start from the clean multiplier and G61. To close the hidden-D comparison, recover or regenerate per-row predictions from the production six-generation TabPFN ensemble with slot phase on Fri18, B, C and F. Align camera and minute with bank truth, reproduce the ensemble baseline, then score the fixed 80/20 blend. Aggregate scores alone cannot reconstruct that blend. Record a separate leaderboard result only if the clean candidate is actually submitted.

## Friday hidden-camera follow-up

On A/E the cached v27ms normalized errors averaged 0.841 hidden, 0.818 missing, 0.676 hidden-future and 0.592 forecast. Run `python experiments/exp_friday_visible_analogs.py` to reproduce `logs/friday_visible_analogs.csv`. Hide both B and G, compare smoothed log counts on shared visible cameras and time of day, and take the median target count of the 15 closest labeled minutes on other recordings. A fixed 25% analog blend with v27ms improved A 0.8728 → 0.8555, E 0.8091 → 0.7819, D 0.6356 → 0.6139 and Sep19 0.5981 → 0.5954. A and E share one Friday. Verify against the production B/G ensemble on aligned rows before building a candidate. No leaderboard measurement for this change.
