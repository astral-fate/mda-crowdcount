"""SPIKE (throwaway): a model trained directly on "the change over the next 15 minutes", judged on the real test-day
folds (validation bank v2 rows of 20260918 / 20260919) against v27ms. Each test day is held out of training (train =
every other recording's released rows: train days, short pieces, the other test day).

Target per window (recording, camera, now): log mean(next 15 min) - log value at now.
Features (all from rows <= now): camera, weekday, time, prayer clock (signed minutes to nearest prayer, which prayer,
Jumu'ah), own trend over 3/5/10/15/30 min, own volatility, own level vs today's mean so far, every A-H camera's 5/10-min
change (crowd flow), plaza mean change, and the change this camera showed at the same offset around the PREVIOUS
prayer today (same-day prayer behaviour).
Prediction per minute ahead h: value_now x exp(change x h / 8) ("ramp"; mean over h = 1..15 equals the change), or flat.

"blind" variant: no own-camera features (for hidden-future: the hidden camera is never seen), level at now = our hidden
prediction at that minute.
  python experiments/exp_change_model.py
"""
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import backtest_validation as V  # noqa: E402
from prayer import NAMES, prayer_features, prayer_times  # noqa: E402

TEST = ["20260918_1100", "20260919_1100"]
SRC = [f"cam_{c}" for c in "ABCDEFGH"]
OWN = ["own_3", "own_5", "own_10", "own_15", "own_30", "own_vol", "own_rel_day", "prev_prayer_chg"]
CTX = ["cam_code", "fri", "tod", "pr_near", "pr_id", "jumuah", "plaza_5", "plaza_10"] + \
      [f"{s}_{k}" for s in SRC for k in (5, 10)]
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)


def load():
    tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rel = pd.concat([tr, te[te.id.isna()]])
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv").set_index("recording")
    Ws = {}
    for r, g in rel.groupby("recording"):
        W = g.pivot_table(index="minute_of_day", columns="unit", values="people")
        Ws[r] = W.reindex(range(int(W.index.min()), int(W.index.max()) + 1))
    return Ws, rec


def frame(W, r, rec, hidden=()):
    """every (minute, camera) of one recording with features + target; `hidden` cameras are blanked as sources."""
    day, wd = rec.at[r, "day"], rec.at[r, "weekday"]
    Wv = W.copy()
    for c in hidden:
        if c in Wv:
            Wv[c] = np.nan
    L = np.log1p(Wv)
    last = L.ffill(limit=5)
    lvl = L.rolling(3, min_periods=2).median()
    fut = np.log1p(Wv[::-1].rolling(15, min_periods=11).mean()[::-1].shift(-1)) - last
    mins = W.index.values
    pf = prayer_features(day, mins, wd)
    pt = prayer_times(pd.Timestamp(day).date())
    times = np.array([pt[n] for n in NAMES])
    # same offset around the previous prayer
    prev_t = np.array([times[i - 1] + n if i > 0 else np.nan for i, n in zip(pf.pr_id.values, pf.pr_near.values)])
    prev_t = np.where(prev_t + 15 <= mins, np.round(prev_t), np.nan)
    chg = {k: lvl - lvl.shift(k) for k in (3, 5, 10, 15, 30)}
    plaza5 = chg[5][[c for c in SRC if c in W]].mean(axis=1)
    plaza10 = chg[10][[c for c in SRC if c in W]].mean(axis=1)
    out = []
    for i, c in enumerate(W.columns):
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
                d[f"{s}_{k}"] = chg[k][s].values if (s in W and s != c) else np.nan
        out.append(d)
    return pd.concat(out, ignore_index=True)


def fit(train, cols):
    t = train[train.y_fut.notna()]
    return lgb.train(PARAMS, lgb.Dataset(t[cols], t.y_fut, categorical_feature=["cam_code"]), 600)


def score(g, col):
    return np.abs(g[col] - g.y).sum() / np.abs(g.ref - g.y).sum()


def main():
    Ws, rec = load()
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[b["copy"].isin(TEST)].reset_index(drop=True)
    b["ours"] = V.predict(b, V.RECIPES["v27ms"])
    full = {r: frame(W, r, rec) for r, W in Ws.items()}
    F = b[b.kind == "forecast"].copy()
    H = b[b.kind == "hidden-future"].copy()
    hid_rows = b[b.kind == "hidden"]
    for d in TEST:
        train = pd.concat([full[r] for r in Ws if r != d], ignore_index=True)
        m_full = fit(train, CTX + OWN)
        m_blind = fit(train, CTX)
        # forecast windows
        f = full[d].set_index(["now", "cam"])
        m = F.day == d
        key = list(zip(F.loc[m, "now"].astype(int), F.loc[m, "cam"]))
        X = f.reindex(key)
        c_full = m_full.predict(X[CTX + OWN])
        c_blind = m_blind.predict(X[CTX])
        h = F.loc[m, "h"].values
        F.loc[m, "ramp"] = np.expm1(X["last"].values + c_full * h / 8)
        F.loc[m, "flat"] = np.expm1(X["last"].values + c_full)
        F.loc[m, "ramp_blind"] = np.expm1(X["last"].values + c_blind * h / 8)
        # hidden-future: blind model with the fold's hidden cameras blanked; level at now = our hidden prediction
        mh = H.day == d
        for hid, g in H[mh].groupby("hid"):
            hidden = re.findall(r"cam_[A-M]", str(hid))
            fh = frame(Ws[d], d, rec, hidden=hidden).set_index(["now", "cam"])
            hr = hid_rows[(hid_rows.day == d) & (hid_rows.hid == hid)].set_index(["cam", "tod"]).ours
            Xh = fh.reindex(list(zip(g.now.astype(int), g.cam)))
            ch = m_blind.predict(Xh[CTX])
            base = np.array([hr.get((c, int(n)), np.nan) for c, n in zip(g.cam, g.now)])
            H.loc[g.index, "ramp_blind"] = np.expm1(np.log1p(base) + ch * g.h.values / 8)
            H.loc[g.index, "base_flat"] = base
        print(d, "done", flush=True)
    Fo = F[F[["ramp", "ours"]].notna().all(axis=1)]
    print(f"\nFORECAST (real test-day folds, {len(Fo)}/{len(F)} rows), lower is better:")
    for c in ["ref", "ours", "flat", "ramp", "ramp_blind"]:
        print(f"  {c:28s} {score(Fo, c):.4f}")
    for w in (0.2, 0.3, 0.5):
        Fo = Fo.assign(bl=(1 - w) * Fo.ours + w * Fo.ramp)
        print(f"  ours x {1 - w:.1f} + change model x {w:.1f}  {score(Fo, 'bl'):.4f}")
    by = Fo.assign(hb=pd.cut(Fo.h, [0, 5, 10, 15]), grp=np.where(Fo.cam.isin([f"cam_{c}" for c in "IJKLM"]), "I-M", "A-H"))
    print(by.groupby(["day"]).apply(lambda x: pd.Series({c: score(x, c) for c in ["ours", "ramp"]}), include_groups=False).round(4))
    print(by.groupby("hb", observed=True).apply(lambda x: pd.Series({c: score(x, c) for c in ["ours", "ramp"]}), include_groups=False).round(4))
    print(by.groupby("cam").apply(lambda x: pd.Series({c: score(x, c) for c in ["ours", "ramp"]}), include_groups=False).round(3).T.to_string())
    Ho = H[H[["ramp_blind", "ours"]].notna().all(axis=1)]
    print(f"\nHIDDEN-FUTURE ({len(Ho)}/{len(H)} rows):")
    for c in ["ref", "ours", "base_flat", "ramp_blind"]:
        print(f"  {c:28s} {score(Ho, c):.4f}")
    for w in (0.3, 0.5):
        Ho = Ho.assign(bl=(1 - w) * Ho.ours + w * Ho.ramp_blind)
        print(f"  ours x {1 - w:.1f} + blind change x {w:.1f}   {score(Ho, 'bl'):.4f}")
    print(Ho.groupby("cam").apply(lambda x: pd.Series({c: score(x, c) for c in ["ours", "ramp_blind"]}), include_groups=False).round(3).T.to_string())
    imp = pd.Series(m_full.feature_importance("gain"), index=CTX + OWN).sort_values(ascending=False)
    print("\ntop features (gain, last fold):", (imp / imp.sum()).head(12).round(3).to_dict())
    F.to_pickle(ROOT / "logs" / "change_model_forecast.pkl"); H.to_pickle(ROOT / "logs" / "change_model_hf.pkl")


if __name__ == "__main__":
    main()
