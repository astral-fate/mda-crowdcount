"""SPIKE (throwaway analysis): where does the forecast error come from? Real test-day folds, forecast holes.

Each forecast window (day, now, camera) is predicted flat at one level. Scores = MAE / host-reference MAE.
  ref            last released value <= 5 min before now (the host reference, = 1.0)
  med5           median of the last 5 released minutes (a less noisy "current level", past only)
  oracle_now     the TRUE smooth level at now (centred 9-min median, uses the future: an oracle), no change
  oracle_change  med5 x the TRUE change over the window (oracle on the change, past-only current level)
  template       med5 x typical change at this point of the prayer clock, learned from other days (past only)
  template_cam   same, per camera when it has enough history
  ours           v27ms as submitted
  python experiments/exp_level_oracles.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import backtest_validation as V  # noqa: E402
from prayer import prayer_features  # noqa: E402

TEST = ["20260918_1100", "20260919_1100"]


def series_table():
    tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rel = pd.concat([tr, te[te.id.isna()]])
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv").set_index("recording")
    S = {}
    for (r, c), g in rel.groupby(["recording", "unit"]):
        s = g.set_index("minute_of_day").people.sort_index()
        S[(r, c)] = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
    return S, rec


def prayer_rel(rec, r, minutes):
    pf = prayer_features(rec.at[r, "day"], np.asarray(minutes), rec.at[r, "weekday"])
    since, until = pf.pr_since.values, pf.pr_until.values
    return np.where(since <= until, since, -until)


def med5(s, now):
    past = s.loc[now - 4:now].dropna()
    return float(past.median()) if len(past) else np.nan


def change_table(S, rec, exclude):
    """log change (mean of next 15 min vs med5 at now) at every minute of every released series except `exclude`."""
    rows = []
    for (r, c), s in S.items():
        if r == exclude:
            continue
        v = s.values
        idx = s.index.values
        for i in range(5, len(v) - 15, 3):
            if np.isnan(v[i]):
                continue
            lvl = np.nanmedian(v[i - 4:i + 1])
            fut = v[i + 1:i + 16]
            if np.isnan(fut).mean() > 0.3 or not np.isfinite(lvl):
                continue
            rows.append((r, c, int(idx[i]), np.log1p(np.nanmean(fut)) - np.log1p(lvl)))
    T = pd.DataFrame(rows, columns=["rec", "cam", "now", "chg"])
    T["rel"] = np.concatenate([prayer_rel(rec, r, g.now.values) for r, g in T.groupby("rec", sort=False)])
    T["bin"] = (np.clip(T.rel, -90, 90) // 5).astype(int)
    return T


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[b["copy"].isin(TEST) & (b.kind == "forecast")].reset_index(drop=True)
    f["ours"] = V.predict(f, V.RECIPES["v27ms"])
    S, rec = series_table()
    for d in TEST:
        T = change_table(S, rec, exclude=d)
        tpl = T.groupby("bin").chg.median()
        tpl_cam = T.groupby(["cam", "bin"]).chg.agg(["median", "size"])
        m = f.day == d
        g = f[m]
        win = g.groupby(["now", "cam"])
        for (now, cam), w in win:
            s = S[(d, cam)]
            lvl = med5(s.loc[:now], now)
            true_now = s.rolling(9, center=True, min_periods=3).median().get(now, np.nan)
            true_chg = np.log1p(w.y.mean()) - np.log1p(lvl)
            rel = prayer_rel(rec, d, [now])[0]
            bn = int(np.clip(rel, -90, 90) // 5)
            c_all = tpl.get(bn, 0.0)
            c_cam = tpl_cam["median"].get((cam, bn), np.nan) if tpl_cam["size"].get((cam, bn), 0) >= 8 else c_all
            ix = w.index
            f.loc[ix, "med5"] = lvl
            f.loc[ix, "oracle_now"] = true_now
            f.loc[ix, "oracle_change"] = np.expm1(np.log1p(lvl) + true_chg)
            f.loc[ix, "template"] = np.expm1(np.log1p(lvl) + c_all)
            f.loc[ix, "template_cam"] = np.expm1(np.log1p(lvl) + c_cam)
    ok = f[["med5", "oracle_now", "ours"]].notna().all(axis=1)
    g = f[ok]
    den = np.abs(g.ref - g.y).sum()
    out = {c: np.abs(g[c] - g.y).sum() / den for c in ["ref", "med5", "oracle_now", "oracle_change", "template",
                                                        "template_cam", "ours"]}
    for w in (0.3, 0.5):
        out[f"ours*(1-{w}) + template_cam*{w}"] = np.abs((1 - w) * g.ours + w * g.template_cam - g.y).sum() / den
    print(f"forecast rows {len(g)}/{len(f)}")
    for k, v in out.items():
        print(f"  {k:32s} {v:.4f}")
    by_h = g.assign(hb=pd.cut(g.h, [0, 5, 10, 15])).groupby("hb", observed=True).apply(
        lambda x: pd.Series({c: np.abs(x[c] - x.y).sum() / np.abs(x.ref - x.y).sum() for c in ["med5", "template_cam", "ours"]}),
        include_groups=False)
    print(by_h.round(3).to_string())


if __name__ == "__main__":
    main()
