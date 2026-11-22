"""Paired live-phase ablation on G61's original four rehearsals.

By default, reproduce G61's original direct-component rehearsal. With
--blend, refit the submitted 70/30 recipe on the same held-out cohorts.
The adoption threshold is a >0.01 mean gain and at least three improved masks.
"""
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb

from exp_saturday_cpu import live_features
from exp_d_specialist import REH, tables, TGT
from exp_d_specialist_hf import build
import features as F
from common import TRAIN_CAMS, plaza_profile, wide
from features import hidden_future_feats
import train as T

LIVE = ["older_trend", "latest_trend", "rebound_share", "falling_share", "rising_share"]


def predict(train, test, columns, cfg=T.SMALL, nl=10, nc=3, weight=None, residual=False):
    X, y = train[columns], np.log1p(train.y)
    if residual:
        y = y - train.lref
    test = test[columns]
    dataset = lgb.Dataset(X, y, weight=weight)
    light = []
    for seed in range(nl):
        params = dict(T.PARAMS, **cfg["lgb"], seed=seed, bagging_seed=seed,
                      feature_fraction_seed=seed, num_threads=2)
        light.append(lgb.train(params, dataset, cfg["rounds"]).predict(test))
    cat = []
    for seed in range(nc):
        model = CatBoostRegressor(loss_function="MAE", iterations=cfg["cat_iter"],
                                  learning_rate=0.05, depth=cfg["cat_depth"],
                                  verbose=False, random_seed=seed, thread_count=2,
                                  allow_writing_files=False)
        cat.append(model.fit(X, y, sample_weight=weight).predict(test, thread_count=2))
    return 0.5 * np.mean(light, axis=0) + 0.5 * np.mean(cat, axis=0)


def blended(raw, recording, truth, baseline_only=False):
    training, observations, rec = tables(raw, recording)
    original_train = pd.read_csv(raw / "train.csv")
    profile = plaza_profile(wide(original_train[original_train.recording != recording], rec))
    visible = [cam for cam in TRAIN_CAMS if cam != TGT]
    keys = list(training)
    day = T.weekday_of(rec, recording)
    safe = observations.drop(columns=TGT, errors="ignore")
    origins = sorted(truth.now.astype(int).unique())
    direct = T.build_hf(training, rec, profile, keys, TGT, visible)
    direct = pd.concat([live_features(g, training[r].reindex(columns=visible))
                        for r, g in direct.groupby("rec", sort=False)]).sort_index()
    valid = F.hidden_future_rows(safe, TGT, visible, origins, profile, day, with_target=False)
    valid = live_features(valid, safe.reindex(columns=visible))
    forecast_train = T.build_forecast(training, rec, profile, keys)
    forecast = F.forecast_rows(safe, origins, [cam for cam in visible if cam in safe], profile, day,
                               with_target=False)
    forecast["lp"] = forecast.lref + predict(forecast_train, forecast, F.FC_FEATS, T.BIG,
                                             nl=3, nc=1, residual=True)
    mapped = forecast.pivot_table(index=["now", "h"], columns="cam", values="lp")
    mapped = mapped.reindex(pd.MultiIndex.from_frame(valid[["now", "h"]]))
    points = pd.DataFrame({f"{cam}_x": mapped[cam].to_numpy() if cam in mapped else np.nan
                           for cam in visible})
    points["tod"] = valid.tod.to_numpy()
    points["sat"] = int(F._wd(day) == "Sat")
    points = F.add_prayer(points, day, "tod")
    hidden = T.build_hidden(training, rec, profile, keys, TGT, visible)
    common = np.expm1(predict(hidden, points, [f"{cam}_x" for cam in visible] + ["tod", "sat"] + F.PR_COLS))
    columns = hidden_future_feats(visible)
    paired = pd.DataFrame({"now": valid.now, "h": valid.h})
    for name, features in (("baseline", columns), ("candidate", columns + LIVE)):
        if baseline_only and name == "candidate":
            break
        pred = np.expm1(predict(direct, valid, features, weight=np.sqrt(direct.y + 1)))
        paired[name] = np.maximum(.7 * pred + .3 * common, 0)
    matched = truth[["now", "h", "y", "ref"]].merge(paired, on=["now", "h"], how="left", validate="one_to_one")
    if baseline_only:
        assert len(matched) == len(truth) and np.isfinite(matched.baseline).all()
        return matched.baseline.to_numpy()
    assert len(matched) == len(truth) and np.isfinite(matched[["baseline", "candidate"]]).all().all()
    den = (matched.y - matched.ref).abs().sum()
    return [(matched[name] - matched.y).abs().sum() / den for name in ("baseline", "candidate")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend", action="store_true")
    args = parser.parse_args()
    results = []
    for mask, (raw, recording, _) in REH.items():
        train, test, truth, visible = build(mask)
        if args.blend:
            baseline, candidate = blended(raw, recording, truth)
        else:
            training_days, observations, _ = tables(raw, recording)
            train = pd.concat([live_features(group, training_days[day].reindex(columns=visible))
                               for day, group in train.groupby("rec", sort=False)]).sort_index()
            test = live_features(test, observations.drop(columns=TGT, errors="ignore"))
            columns = hidden_future_feats(visible)
            den = (truth.y - truth.ref).abs().sum()
            baseline, candidate = [
                np.abs(np.expm1(predict(train, test, features)).clip(min=0) - truth.y.to_numpy()).sum() / den
                for features in (columns, columns + LIVE)
            ]
        row = dict(mask=mask, source_day=recording, rows=len(truth), baseline=baseline,
                   candidate=candidate, delta=candidate - baseline)
        results.append(row)
        print(row, flush=True)
    results = pd.DataFrame(results)
    results.to_csv(T.ROOT / "logs" / ("g61_live_phase_blend.csv" if args.blend else "g61_live_phase.csv"), index=False)
    mean = results.delta.mean()
    wins = results.delta.lt(0).sum()
    print(f"Mean delta {mean:+.6f}, {wins}/4 improved. {'PASS' if mean < -.01 and wins >= 3 else 'FAIL'}")


if __name__ == "__main__":
    main()
