"""Forecast shrinkage toward the host reference when the production members disagree (validation bank v2).

Rule, fixed before running: disagreement d = standard deviation of log1p over the six production forecast members
(gbm, chronos, chronos_zs, timesfm, moirai, tabpfn_v2), all available at the cutoff. Rows with d above the 80th
percentile of the fitting days' d are pulled toward the host reference (the last observed level, `ref`):
    corrected = (1 - a) * blend + a * ref,  a from {0, 0.1, 0.2, 0.3, 0.4, 0.5}
The threshold and `a` are fitted on the other source days (mean forecast ratio over their copies) and applied to the
held-out day. Same copies, blend and bar as exp_prayer_transition.py: adopt only if the forecast ratio drops by >0.01
averaged by source day, improves on a majority of source days, and improves on the Sep 19 proxy fold.
    python experiments/exp_disagreement_shrink.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from backtest_validation import copy_scores, predict  # noqa: E402
from exp_prayer_transition import BLEND, COPIES, SATURDAY  # noqa: E402

MEMBERS = ["gbm", "chronos", "chronos_zs", "timesfm", "moirai", "tabpfn_v2"]
GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
QUANTILE = 0.8


def shrink(rows, threshold, a):
    pull = rows.disagreement.gt(threshold).to_numpy() * a
    return (1 - pull) * rows.baseline.to_numpy() + pull * rows.ref.to_numpy()


def main():
    rows = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    rows = rows[(rows.kind == "forecast") & rows["copy"].isin(COPIES)].dropna(subset=["y", "ref"])
    rows = rows.dropna(subset=MEMBERS).reset_index(drop=True)
    for column in ("kind", "copy", "src_day"):  # pandas 3 Arrow strings break backtest_validation's numpy masks
        rows[column] = rows[column].astype(object)
    rows["baseline"] = predict(rows, BLEND)
    rows["disagreement"] = np.log1p(rows[MEMBERS].clip(lower=0)).std(axis=1)
    rows["corrected"] = rows.baseline
    fitted = {}
    for day in rows.src_day.unique():
        held = rows.src_day.eq(day)
        fit = rows[~held]
        threshold = fit.disagreement.quantile(QUANTILE)
        # mean over the fitting days of each day's mean copy ratio, as the bar weighs days
        day_of = fit.groupby("copy").src_day.first()
        score = {a: copy_scores(fit, shrink(fit, threshold, a)).groupby(day_of).mean().mean() for a in GRID}
        a = min(score, key=score.get)
        fitted[day] = (threshold, a)
        rows.loc[held, "corrected"] = shrink(rows[held], threshold, a)

    scores = pd.DataFrame({name: copy_scores(rows, rows[name]) for name in ("baseline", "corrected")})
    scores["delta"] = scores.corrected - scores.baseline
    scores["source_day"] = rows.groupby("copy").src_day.first()
    by_day = scores.groupby("source_day")[["baseline", "corrected", "delta"]].mean()
    by_day["threshold"], by_day["a"] = zip(*(fitted[d] for d in by_day.index))
    gain, wins = by_day.delta.mean(), int((by_day.delta < 0).sum())
    passed = gain < -0.01 and wins > len(by_day) / 2 and scores.loc[SATURDAY, "delta"] < 0
    print(f"{len(rows)} labelled forecast rows with all six members\n")
    print("By copy\n" + scores.round(4).to_string())
    print("\nBy source day (held out)\n" + by_day.round(4).to_string())
    print(f"\nForecast delta {gain:+.4f}, {wins}/{len(by_day)} days improved, "
          f"Sep 19 proxy {scores.loc[SATURDAY, 'delta']:+.4f}. {'PASS' if passed else 'FAIL'}")
    # diagnostic only (not the test): fixed a on all days with the pooled threshold
    threshold = rows.disagreement.quantile(QUANTILE)
    day_of = scores.source_day
    print("\nDiagnostic, fixed a (pooled threshold):",
          {a: round(copy_scores(rows, shrink(rows, threshold, a)).groupby(day_of).mean().mean(), 4) for a in GRID})
    scores.to_csv(ROOT / "logs" / "disagreement_shrink.csv")


if __name__ == "__main__":
    main()
