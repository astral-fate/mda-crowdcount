"""Paired production-bank tests for donor residuals and forecast disagreement.

Fixed before scoring: require mean source-day delta < -0.01, a majority of
source days improving, improvement on the September 19 proxy, and a majority
of Saturday-layout masks (B/C/F) improving. Tune no thresholds on the scores.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from backtest_validation import CHECKS, RECIPES, copy_scores, predict
from common import load, wide
from exp_prayer_transition import BLEND, SATURDAY
from features import PARTNER
import train as T

COPIES = CHECKS["new without short pieces"]


def compare(rows, baseline, candidate, active, name):
    assert np.isfinite(baseline).all() and np.isfinite(candidate).all()
    scores = pd.DataFrame({"baseline": copy_scores(rows, baseline),
                           "candidate": copy_scores(rows, candidate)})
    scores["delta"] = scores.candidate - scores.baseline
    cells = rows.assign(active=active).groupby("copy")
    scores["source_day"] = cells.src_day.first()
    scores["rows"] = cells.size()
    scores["eligible"] = cells.active.sum()
    by_day = scores.groupby("source_day")[["baseline", "candidate", "delta"]].mean()
    mean = by_day.delta.mean()
    sat = scores.loc[["B", "C", "F"], "delta"]
    passed = (mean < -.01 and by_day.delta.lt(0).sum() > len(by_day) / 2
              and scores.at[SATURDAY, "delta"] < 0 and sat.lt(0).sum() >= 2)
    scores.to_csv(ROOT / "logs" / f"{name}.csv")
    print(name, "\n", scores.round(5).to_string(), "\n", by_day.round(5).to_string())
    print(f"Mean {mean:+.6f}. {'PASS' if passed else 'FAIL'}", flush=True)
    return passed


def forecast(rows):
    # Treat the zero-shot average as one of the four production blend slots.
    slots = rows[["gbm", "chronos", "tabpfn_v2"]].assign(
        zero=rows[["chronos_zs", "timesfm", "moirai"]].mean(axis=1))
    spread = slots.max(axis=1) - slots.min(axis=1)
    active = slots.notna().all(axis=1) & (spread > .30 * slots.median(axis=1).clip(lower=10))
    baseline = predict(rows, BLEND)
    candidate = np.where(active, .85 * baseline + .15 * rows.ref, baseline)
    return compare(rows, baseline, candidate, active, "forecast_disagreement_shrink")


def testday_gaps(observations, group, round_number):
    available = observations.dropna(axis=1, how="all")
    T.RNG = np.random.default_rng(900 + int(round_number))
    gaps = T.simulate_gaps(available, 40)
    geometry = {(cam, minute): (start, end)
                for cam, start, end in gaps for minute in range(start, end + 1)}
    for entry in group.itertuples():
        start = int(entry.tod - entry.pos)
        end = start + int(entry.glen) - 1
        assert geometry[(entry.cam, entry.tod)] == (start, end)
        assert np.isclose(observations.at[entry.tod, entry.cam], entry.y)
        edges = observations.loc[[start - 1, end + 1], entry.cam].to_numpy()
        fraction = (entry.tod - start + 1) / (end - start + 2)
        assert np.isclose(entry.ref, edges[0] + fraction * (edges[1] - edges[0]))
    masked = available.copy()
    for cam, start, end in gaps:
        masked.loc[start:end, cam] = np.nan
    return masked, geometry


def replica_gaps(copy, recording, recordings):
    raw = ROOT / "data" / "replica" / copy / "raw"
    test = pd.read_csv(raw / "test.csv")
    truth = pd.read_csv(raw / "truth.csv")
    target = truth[truth.kind.eq("missing")].sort_values(["unit", "minute_of_day"]).copy()
    group = (target.unit.ne(target.unit.shift()) | target.minute_of_day.diff().ne(1)).cumsum()
    target["start"] = target.groupby(group).minute_of_day.transform("min")
    target["end"] = target.groupby(group).minute_of_day.transform("max")
    geometry = {(r.unit, r.minute_of_day): (r.start, r.end) for r in target.itertuples()}
    known = target.set_index(["unit", "minute_of_day"]).truth
    return wide(test[test.id.isna()], recordings)[recording], geometry, known


def missing(rows):
    _, test, recordings = load()
    released = wide(test[test.id.isna()], recordings)
    rows = rows.copy()
    rows["shape"] = 0.0
    rows["eligible"] = False
    rows["hour"] = -1
    for (copy, recording), cohort in rows.groupby(["copy", "day"]):
        if copy in COPIES[:2]:
            masks = [(g, *testday_gaps(released[recording], g, number))
                     for number, g in cohort.groupby("round")]
        else:
            observed, geometry, known = replica_gaps(copy, recording, recordings)
            np.testing.assert_allclose(known.reindex(list(zip(cohort.cam, cohort.tod))), cohort.y)
            masks = [(cohort, observed, geometry)]
        for group, observed, geometry in masks:
            for r in group.itertuples():
                start, end = geometry[(r.cam, r.tod)]
                left, right = start - 1, end + 1
                rows.at[r.Index, "hour"] = (start + end) // 120
                donor = PARTNER.get(r.cam)
                if donor not in observed or left // 60 != right // 60:
                    continue
                bracket = observed[donor].reindex(range(left, right + 1)).to_numpy()
                if np.isfinite(bracket).all():
                    frac = (r.tod - left) / (right - left)
                    rows.at[r.Index, "shape"] = bracket[r.tod - left] - ((1 - frac) * bracket[0] + frac * bracket[-1])
                    rows.at[r.Index, "eligible"] = True

    recipe = {"missing": RECIPES["v27ms"]["missing"]}
    baseline = pd.Series(predict(rows, recipe), index=rows.index)
    candidate = baseline.copy()
    residual = rows.y - baseline
    # Hold out the entire hour within the copy, including all its simulated rounds.
    for (tag, hour), held in rows.groupby(["copy", "hour"]):
        fit = rows[rows["copy"].eq(tag) & rows.hour.ne(hour) & rows.eligible]
        for cam, donors in fit.groupby("cam"):
            x = donors["shape"].to_numpy()
            scale = np.clip(x @ residual.loc[donors.index] / (x @ x + 25 * len(x)), 0, 2)
            idx = held.index[held.cam.eq(cam) & held.eligible]
            cap = .15 * baseline.loc[idx].clip(lower=10)
            candidate.loc[idx] = (baseline.loc[idx] + (scale * rows.loc[idx, "shape"]).clip(-cap, cap)).clip(lower=0)
    return compare(rows, baseline, candidate, rows.eligible, "missing_donor_production")


def main():
    bank = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    bank = bank[bank["copy"].isin(COPIES)].dropna(subset=["y", "ref"])
    forecast(bank[bank.kind.eq("forecast")])
    missing(bank[bank.kind.eq("missing")])


if __name__ == "__main__":
    main()
