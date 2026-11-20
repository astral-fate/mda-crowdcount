"""Test one causal correction to the production forecast blend on validation bank v2.

Fixed protocol: correct up to 25% of the host reference within 30 minutes of
prayer. Adopt only if the forecast ratio drops by >0.01 averaged by source day,
improves on a majority of source days, and improves on the Sep 19 proxy fold.

Run from the checkout with:
    python experiments/exp_prayer_transition.py
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from backtest_validation import CHECKS, copy_scores, predict  # noqa: E402
from prayer import prayer_times  # noqa: E402

COPIES = CHECKS["new without short pieces"]
SATURDAY = "20260919_1100"
BLEND = {"forecast": {
    "gbm": 0.10,
    "chronos": 0.125,
    ("chronos_zs", "timesfm", "moirai"): 0.375,
    "tabpfn_v2": 0.40,
}}


def read_released(path):
    raw = pd.read_csv(path)
    return raw.loc[raw.id.isna(), ["recording", "unit", "minute_of_day", "people"]]


def window_features(rows, released):
    minutes = released.pivot_table(index="minute_of_day", columns="unit", values="people")
    features = {}
    for now in rows.now.unique():
        now = int(now)
        # Use the same cameras in both intervals, excluding cameras without enough observations.
        history = minutes.loc[now - 9:now].reindex(range(now - 9, now + 1))
        recent, prior = history.iloc[5:], history.iloc[:5]
        valid = (recent.count() >= 3) & (prior.count() >= 3)
        before, latest = prior.loc[:, valid].median(), recent.loc[:, valid].median()
        trend = (latest - before) / before.clip(lower=10)
        features[now] = (trend.median() if len(trend) else 0.0, trend.to_dict())
    plaza = np.array([features[now][0] for now in rows.now])
    own = np.array([features[now][1].get(cam, 0.0) for now, cam in zip(rows.now, rows.cam)])
    day = datetime.strptime(rows.src_day.iloc[0][:8], "%Y%m%d").date()
    times = np.array(list(prayer_times(day).values()))
    delta = rows.now.to_numpy()[:, None] - times
    nearest = delta[np.arange(len(rows)), np.abs(delta).argmin(axis=1)]
    phase = np.column_stack((np.clip(-nearest / 30, 0, 1), np.clip(nearest / 30, 0, 1)))
    trend = np.column_stack((plaza, own)).clip(-1, 1)
    return np.column_stack((phase, trend, phase[:, :1] * trend, phase[:, 1:] * trend)), np.abs(nearest) <= 30


def correction(features, target, weights):
    # Smooth absolute error with L2 regularization. Average the loss per source day.
    def objective(beta):
        error = features @ beta - target
        smooth = np.hypot(error, 0.05)
        loss = weights @ (smooth - 0.05) + 0.1 * (beta @ beta)
        gradient = features.T @ (weights * error / smooth) + 0.2 * beta
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def evaluate(rows, observations):
    rows = rows.reset_index(drop=True).copy()
    rows["baseline"] = predict(rows, BLEND)
    columns = np.empty((len(rows), 8))
    near = np.zeros(len(rows), dtype=bool)
    for tag, group in rows.groupby("copy"):
        released = observations[tag]
        released = released[released.recording == group.day.iloc[0]]
        if released.empty:
            raise ValueError(f"No released data for {tag} / {group.day.iloc[0]}")
        columns[group.index], near[group.index] = window_features(group, released)

    windows = ["copy", "cam", "now"]
    rows["window_level"] = rows.groupby(windows).ref.transform("median").clip(lower=10)
    residual = rows.y - rows.baseline
    rows["oracle"] = rows.baseline + residual.groupby([rows[k] for k in windows]).transform("median")
    rows["normalized_residual"] = residual / rows.window_level
    first = ~rows.duplicated(windows)
    rows["window_residual"] = rows.groupby(windows).normalized_residual.transform("median")
    rows["corrected"] = rows.baseline
    for day in rows.src_day.unique():
        held = rows.src_day.eq(day).to_numpy()
        fit = ~held & first.to_numpy() & near
        if not fit.any():
            raise ValueError(f"No training windows near prayer with {day} held out")
        fit_days = rows.loc[fit, "src_day"]
        weights = (1 / fit_days.map(fit_days.value_counts())).to_numpy()
        beta = correction(columns[fit], rows.loc[fit, "window_residual"].to_numpy(), weights / weights.sum())
        valid = held & near
        adjustment = (columns[valid] @ beta).clip(-0.25, 0.25) * rows.loc[valid, "window_level"]
        rows.loc[valid, "corrected"] = (rows.loc[valid, "baseline"] + adjustment).clip(lower=0)

    scores = pd.DataFrame({name: copy_scores(rows, rows[name]) for name in ("baseline", "oracle", "corrected")})
    scores["delta"] = scores.corrected - scores.baseline
    scores["source_day"] = rows.groupby("copy").src_day.first()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "prayer_transition.csv")
    args = parser.parse_args()
    data = args.data_dir
    bank = data / "cache" / "bank_v2.pkl"
    paths = {tag: data / ("raw" if tag in COPIES[:2] else f"replica/{tag}/raw") / "test.csv" for tag in COPIES}
    missing = [path for path in (bank, *dict.fromkeys(paths.values())) if not path.is_file()]
    if missing:
        parser.exit(2, "Missing experiment inputs:\n" + "\n".join(map(str, missing)) + "\n")

    rows = pd.read_pickle(bank)
    rows = rows[(rows.kind == "forecast") & rows["copy"].isin(COPIES)].dropna(subset=["y", "ref"])
    if set(rows["copy"]) != set(COPIES):
        parser.error(f"Missing labelled forecast copies: {sorted(set(COPIES) - set(rows['copy']))}")
    required = {"gbm", "chronos", "chronos_zs", "timesfm", "moirai", "tabpfn_v2"}
    if not required <= set(rows.columns):
        parser.error(f"Missing production model columns: {sorted(required - set(rows.columns))}")
    observations = {path: read_released(path) for path in dict.fromkeys(paths.values())}
    scores = evaluate(rows, {tag: observations[path] for tag, path in paths.items()})
    by_day = scores.groupby("source_day").mean()
    gain = by_day.delta.mean()
    wins = (by_day.delta < 0).sum()
    passed = gain < -0.01 and wins > len(by_day) / 2 and scores.loc[SATURDAY, "delta"] < 0
    print("By copy\n" + scores.round(4).to_string())
    print("\nBy source day\n" + by_day.round(4).to_string())
    print(f"Forecast delta {gain:+.4f}, {wins}/{len(by_day)} days improved. {'PASS' if passed else 'FAIL'}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output)


if __name__ == "__main__":
    main()
