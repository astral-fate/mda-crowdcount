"""CPU screening against interpolation and a single Camera D GBM.

Use leave-hour-out fitting for simulated missing gaps and leave-source-day-out
fitting for hidden-future. A screen needs an average reduction >0.01 and a
majority of Saturday-like cells improved before testing against production.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from common import ALL_CAMS, load, plaza_profile, wide
from features import DAYINFO, PARTNER, hidden_future_feats, hidden_future_rows
from make_replica import real_gap_spans
from replica_layouts import SAT
from score_replica import references

CAM = "cam_D"
VIS = [camera for camera in ALL_CAMS if camera != CAM]


def bridge(values):
    return np.linspace(values[0], values[-1], len(values))


def missing_scores(test, recordings):
    released = wide(test[test.id.isna()], recordings)[SAT]
    spans = real_gap_spans(test, SAT)
    lengths = sorted({(cam, end - start + 1) for cam, start, end in spans})
    rows = []
    for cam, length in lengths:
        if cam not in released or not 5 <= length <= 20:
            continue
        partner = PARTNER.get(cam)
        for left in range(released.index.min(), released.index.max() - length, 5):
            right = left + length + 1
            if left // 60 != right // 60:
                continue
            target = released[cam].loc[left:right].to_numpy()
            if not np.isfinite(target).all():
                continue
            shape = np.zeros(length)
            available = False
            if partner in released:
                donor = released[partner].loc[left:right].to_numpy()
                if np.isfinite(donor).all():
                    shape = (donor - bridge(donor))[1:-1]
                    available = True
            rows.extend(zip([left // 60] * length, [cam] * length, target[1:-1],
                            bridge(target)[1:-1], shape, [available] * length))
    gaps = pd.DataFrame(rows, columns=["hour", "cam", "y", "baseline", "shape", "available"])
    gaps["candidate"] = gaps.baseline
    for hour, held in gaps.groupby("hour"):
        train = gaps[gaps.hour.ne(hour) & gaps.available]
        for cam, donors in train.groupby("cam"):
            x = donors["shape"].to_numpy()
            # Ridge shrinkage toward interpolation, with a fixed nonnegative gain.
            scale = np.clip(x @ (donors.y - donors.baseline) / (x @ x + 25 * len(x)), 0, 2)
            idx = held.index[held.cam.eq(cam)]
            gaps.loc[idx, "candidate"] = (gaps.loc[idx, "baseline"] + scale * gaps.loc[idx, "shape"]).clip(lower=0)
    gaps["ref"] = gaps.baseline
    return summarize(gaps, "hour")


def live_features(frame, observations):
    live = {}
    for now in frame.now.unique():
        now = int(now)
        counts = observations.loc[now - 19:now].reindex(range(now - 19, now + 1))
        first, middle, latest = counts.iloc[:10], counts.iloc[10:15], counts.iloc[15:]
        keep = (first.count() >= 5) & (middle.count() >= 3) & (latest.count() >= 3)
        earlier = np.log1p(first.loc[:, keep].median())
        prev = np.log1p(middle.loc[:, keep].median())
        current = np.log1p(latest.loc[:, keep].median())
        before, after = prev - earlier, current - prev
        live[now] = [before.median(), after.median(),
                     ((before < -.05) & (after > .05)).mean(),
                     (after < -.05).mean(), (after > .05).mean()]
    added = pd.DataFrame.from_dict(live, orient="index", columns=[
        "older_trend", "latest_trend", "rebound_share", "falling_share", "rising_share"])
    added = added.reindex(frame.now).set_axis(frame.index)
    return frame.join(added.where(frame.n_pr_since.le(35) | frame.n_pr_until.le(20), 0.0, axis=0))


def summarize(frame, key):
    metrics = []
    for tag, cell in frame.groupby(key):
        den = (cell.y - cell.ref).abs().sum()
        base = (cell.y - cell.baseline).abs().sum()
        alt = (cell.y - cell.candidate).abs().sum()
        metrics.append({key: tag, "rows": len(cell), "baseline": base / den,
                        "candidate": alt / den, "delta": (alt - base) / den,
                        "baseline_sae": base, "candidate_sae": alt, "reference_sae": den})
    return pd.DataFrame(metrics)


def hidden_future_scores(train, test, recordings):
    observed = pd.concat([train, test[test.id.isna()]], ignore_index=True)
    observed = wide(observed, recordings)
    base_features = hidden_future_feats(VIS)
    results = []
    for tag in "BCF":
        raw = ROOT / "data" / "replica" / tag / "raw"
        mask = pd.read_csv(raw / "test.csv")
        truth = references(tag)
        truth = truth[truth.kind.eq("hidden-future") & truth.unit.eq(CAM)].dropna(subset=["truth", "ref"])
        record = truth.recording.iloc[0]
        fit_wide = {r: w for r, w in observed.items() if r[:8] != record[:8] and CAM in w}
        profile = plaza_profile(fit_wide)
        training = pd.concat([
            live_features(hidden_future_rows(w, CAM, VIS, w.index[::3], profile, r), w.drop(columns=CAM))
            for r, w in fit_wide.items()
        ], ignore_index=True)
        safe = wide(mask[mask.id.isna() & mask.unit.ne(CAM)], recordings)[record]
        valid = hidden_future_rows(safe, CAM, VIS, sorted(truth.now_minute_of_day.unique()),
                                   profile, record, with_target=False).drop(columns="y")
        valid = live_features(valid, safe)
        truth = truth.rename(columns={"now_minute_of_day": "now", "minute_of_day": "tod", "truth": "y"})
        valid = truth.merge(valid, on=["now", "tod"], validate="one_to_one")
        added = [c for c in training if c.endswith(("_trend", "_share"))]
        for name, columns in [("baseline", base_features), ("candidate", base_features + added)]:
            model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, max_leaf_nodes=15,
                                                  l2_regularization=2, early_stopping=False, random_state=0)
            model.fit(training[columns], np.log1p(training.y), sample_weight=np.sqrt(training.y + 1))
            valid[name] = np.expm1(model.predict(valid[columns])).clip(min=0)
        results.append(valid.assign(mask=tag, source_day=record))
    frame = pd.concat(results, ignore_index=True)
    return summarize(frame, "mask").merge(frame[["mask", "source_day"]].drop_duplicates(), on="mask")


def main():
    train, test, recordings = load()
    DAYINFO.update({row.recording: (row.day, row.weekday) for row in recordings.itertuples()})
    missing = missing_scores(test, recordings)
    hidden = hidden_future_scores(train, test, recordings)
    for name, scores in [("missing_donor", missing), ("hidden_future_live_phase", hidden)]:
        scores.to_csv(ROOT / "logs" / f"saturday_{name}_cpu.csv", index=False)
        print(name, "\n", scores.round(4).to_string(index=False))
        print("Pooled:", scores.baseline_sae.sum() / scores.reference_sae.sum(),
              "->", scores.candidate_sae.sum() / scores.reference_sae.sum())
        print("Mean delta:", scores.delta.mean(), "wins:", scores.delta.lt(0).sum(), "/", len(scores))
    print("Hidden-future equal-source-day delta:", hidden.groupby("source_day").delta.mean().mean())


if __name__ == "__main__":
    main()
