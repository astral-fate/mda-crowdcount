"""Change model (v30cf): predicts the change in a camera's crowd over the next 15 minutes from the OTHER cameras' recent
movement and the prayer clock, without the camera's own history ("blind"), so it works for hidden cameras.

Why: crowd flows between cameras. A, E, F and D move ~5-7 min before B and G (experiments/exp_crowd_flow.py), and the
hidden-future error is mostly the level over the next 15 minutes (experiments/exp_error_budget.py). On the real
test-day folds, 0.7 x v27ms + 0.3 x this model took hidden-future from 0.559 to 0.523 (experiments/exp_change_model.py,
docs/ablation_log.md G9).

Target per (recording, camera, now): log1p(mean of the next 15 minutes) - log1p(value at now).
Inputs (rows <= now only, competition rule for forecast / hidden-future holes): camera, weekday, time, prayer clock,
every A-H camera's 5/10-minute change (hidden cameras blanked), plaza mean change.
Prediction for minute now + h: base x exp(change x h / 8), whose log-mean over h = 1..15 equals the change.
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from prayer import NAMES, prayer_features, prayer_times

ROOT = Path(__file__).resolve().parents[1]
SRC = [f"cam_{c}" for c in "ABCDEFGH"]
CTX = ["cam_code", "fri", "tod", "pr_near", "pr_id", "jumuah", "plaza_5", "plaza_10"] + \
      [f"{s}_{k}" for s in SRC for k in (5, 10)]
OWN = ["own_3", "own_5", "own_10", "own_15", "own_30", "own_vol", "own_rel_day", "prev_prayer_chg"]
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
ROUNDS = 600


def load_released():
    """{recording: wide minute x camera table of every released row}, recordings table."""
    raw = ROOT / "data" / "raw"
    tr, te = pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv")
    rel = pd.concat([tr, te[te.id.isna()]])
    rec = pd.read_csv(raw / "recordings.csv").set_index("recording")
    Ws = {}
    for r, g in rel.groupby("recording"):
        W = g.pivot_table(index="minute_of_day", columns="unit", values="people")
        Ws[r] = W.reindex(range(int(W.index.min()), int(W.index.max()) + 1))
    return Ws, rec


def frame(W, r, rec, hidden=()):
    """one row per (minute, camera) with features (rows <= that minute only) and the target y_fut.
    `hidden` cameras are blanked as inputs but still get rows, so they can be predicted."""
    day, wd = rec.at[r, "day"], rec.at[r, "weekday"]
    Wv = W.reindex(columns=sorted(set(W.columns) | set(hidden))).copy()
    for c in hidden:
        Wv[c] = np.nan
    L = np.log1p(Wv)
    last = L.ffill(limit=5)
    lvl = L.rolling(3, min_periods=2).median()
    fut = np.log1p(Wv[::-1].rolling(15, min_periods=11).mean()[::-1].shift(-1)) - last
    mins = Wv.index.values
    pf = prayer_features(day, mins, wd)
    pt = prayer_times(pd.Timestamp(day).date())
    times = np.array([pt[n] for n in NAMES])
    prev_t = np.array([times[i - 1] + n if i > 0 else np.nan for i, n in zip(pf.pr_id.values, pf.pr_near.values)])
    prev_t = np.where(prev_t + 15 <= mins, np.round(prev_t), np.nan)
    chg = {k: lvl - lvl.shift(k) for k in (3, 5, 10, 15, 30)}
    vis = [c for c in SRC if c in Wv and c not in hidden]
    plaza5, plaza10 = chg[5][vis].mean(axis=1), chg[10][vis].mean(axis=1)
    out = []
    for c in Wv.columns:
        d = pd.DataFrame({"rec": r, "cam": c, "now": mins, "y_fut": fut[c].values, "last": last[c].values,
                          "cam_code": int(c[-1], 36), "fri": int(wd == "Fri"), "tod": mins,
                          "pr_near": pf.pr_near.values, "pr_id": pf.pr_id.values, "jumuah": pf.pr_jumuah.values,
                          "plaza_5": plaza5.values, "plaza_10": plaza10.values})
        for k in (3, 5, 10, 15, 30):
            d[f"own_{k}"] = chg[k][c].values
        d["own_vol"] = L[c].diff().rolling(10, min_periods=5).std().values
        d["own_rel_day"] = (last[c] - L[c].expanding(min_periods=10).mean()).values
        fs = fut[c]
        d["prev_prayer_chg"] = [fs.get(int(t), np.nan) if np.isfinite(t) else np.nan for t in prev_t]
        for s in SRC:
            for k in (5, 10):
                d[f"{s}_{k}"] = chg[k][s].values if (s in vis and s != c) else np.nan
        out.append(d)
    return pd.concat(out, ignore_index=True)


def fit_blind(frames):
    t = pd.concat(frames, ignore_index=True)
    t = t[t.y_fut.notna()]
    return lgb.train(PARAMS, lgb.Dataset(t[CTX], t.y_fut, categorical_feature=["cam_code"]), ROUNDS)


def ramp(base, change, h):
    """prediction for minute now + h from a level `base` at now and a predicted 15-minute log change."""
    return np.expm1(np.log1p(np.asarray(base, float)) + np.asarray(change, float) * np.asarray(h, float) / 8)
