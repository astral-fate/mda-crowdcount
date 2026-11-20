"""Feature engineering from the EDA (docs/eda.md section 7): the test week is 6-30% busier than the training week,
so models that learn a camera's LEVEL from other days under-predict hidden / hidden-future holes.

Day-scale features (typical profiles from the TRAINING days of each fold only, never the held-out day):
  dev_<v>  = log level of visible camera v now - its typical log level at this time of day
  dev_mean = mean over visible cameras (how much busier the plaza is than usual right now)
  typ_tgt  = the hidden camera's typical log level at this time of day
  hidden:        centred 15-min means (whole table allowed)
  hidden-future: trailing 30-min means up to `now` (no row after now)
Also tested: same-week weighting (the other test day x3 in training).
GBM (3 LightGBM + CatBoost, as production) on the cv2 TEST-DAY folds, all cameras (primary proxy) and B/G/D.
  python experiments/exp_dayscale.py
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import exp_tabpfn_more as EM
import exp_tabpfn_fc_hidIM as FI
from common import TRAIN_CAMS
from features import hidden_feats, hidden_future_feats

W, rows = FI.W, EM.rows
TEST = rows["test_recs"]


def typical(recs, cam, win=15):
    """typical log level of `cam` per minute-of-day over the given recordings (centred rolling mean, smoothed)."""
    parts = [np.log1p(W[r][cam].rolling(win, center=True, min_periods=5).mean()) for r in recs if cam in W[r].columns]
    if not parts:
        return pd.Series(np.nan, index=range(1440))
    t = pd.concat(parts, axis=1).mean(axis=1).reindex(range(1440))
    return t.interpolate(limit_area="inside").rolling(15, center=True, min_periods=1).mean()


def add_hidden(df, r, vis, tgt, others):
    tod = df.index.values if "tod" not in df.columns else df.tod.values
    devs = []
    for v in vis:
        if v not in W[r].columns:
            df[f"dev_{v}"] = np.nan
            continue
        now = np.log1p(W[r][v].rolling(15, center=True, min_periods=5).mean()).reindex(tod).values
        df[f"dev_{v}"] = now - typical(others, v).reindex(tod).values
        devs.append(f"dev_{v}")
    df["dev_mean"] = df[devs].mean(axis=1) if devs else np.nan
    df["typ_tgt"] = typical(others, tgt).reindex(tod).values
    return df


def add_hf(df, r, vis, tgt, others):
    devs = []
    for v in vis:
        if v not in W[r].columns:
            df[f"dev_{v}"] = np.nan
            continue
        trail = np.log1p(W[r][v].rolling(30, min_periods=5).mean())  # trailing window: only rows <= now
        df[f"dev_{v}"] = trail.reindex(df.now.values).values - typical(others, v).reindex(df.now.values).values
        devs.append(f"dev_{v}")
    df["dev_mean"] = df[devs].mean(axis=1)
    df["typ_tgt"] = typical(others, tgt).reindex(df.tod.values).values
    df["typ_tgt_now"] = typical(others, tgt).reindex(df.now.values).values
    return df


def run_hf():
    acc = {}
    for key, vis, ftr, fte, htr, hte in EM.hf_cases():
        _, hold, hid, tgt = key
        others = [r for r in rows["recs"] if r != hold]
        parts = []
        for r in others:
            if (r, hid, tgt) in rows["hf"]:
                o2 = [x for x in rows["recs"] if x != r and x != hold]  # typical profile excludes the row's own day
                parts.append(add_hf(rows["hf"][(r, hid, tgt)].copy(), r, vis, tgt, o2).assign(rec=r))
        tr = pd.concat(parts, ignore_index=True)
        te = add_hf(fte.copy(), hold, vis, tgt, others)
        f0 = hidden_future_feats(vis)
        f1 = f0 + [f"dev_{v}" for v in vis] + ["dev_mean", "typ_tgt", "typ_tgt_now"]
        w = np.sqrt(tr.y + 1).values
        wsw = w * np.where(tr.rec.isin(TEST), 3.0, 1.0)
        c = {"base": np.expm1(EM.ens(tr[f0], np.log1p(tr.y), te[f0], w)),
             "+dayscale": np.expm1(EM.ens(tr[f1], np.log1p(tr.y), te[f1], w)),
             "+same-week x3": np.expm1(EM.ens(tr[f0], np.log1p(tr.y), te[f0], wsw)),
             "+both": np.expm1(EM.ens(tr[f1], np.log1p(tr.y), te[f1], wsw))}
        rc, rk = EM.ref_cam(htr, hte, vis)
        ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values)
        for grp in ["all", hold[4:8]] + (["B/G/D"] if tgt in ("cam_B", "cam_G", "cam_D") else []):
            ok = ~np.isnan(ref) & ~np.isnan(fte.y.values)
            for n, p in c.items():
                a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - fte.y.values[ok]).sum(); a[1] += np.abs(ref[ok] - fte.y.values[ok]).sum()
    for g, d in acc.items():
        print(f"HF     {g:6s}", {n: round(a / b, 4) for n, (a, b) in d.items()}, flush=True)


def run_hidden():
    acc = {}
    for (hold, hid, tgt), fte in rows["hid"].items():
        if hold not in TEST:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        others = [r for r in rows["recs"] if r != hold]
        parts = []
        for r in others:
            if (r, hid, tgt) in rows["hid"]:
                o2 = [x for x in rows["recs"] if x != r and x != hold]
                parts.append(add_hidden(rows["hid"][(r, hid, tgt)].copy(), r, vis, tgt, o2).assign(rec=r))
        tr = pd.concat(parts)
        te = add_hidden(fte.copy(), hold, vis, tgt, others)
        f0 = hidden_feats(vis)
        f1 = f0 + [f"dev_{v}" for v in vis] + ["dev_mean", "typ_tgt"]
        wsw = np.where(tr.rec.isin(TEST), 3.0, 1.0)
        c = {"base": np.expm1(EM.ens(tr[f0], np.log1p(tr.y), te[f0])),
             "+dayscale": np.expm1(EM.ens(tr[f1], np.log1p(tr.y), te[f1])),
             "+same-week x3": np.expm1(EM.ens(tr[f0], np.log1p(tr.y), te[f0], wsw)),
             "+both": np.expm1(EM.ens(tr[f1], np.log1p(tr.y), te[f1], wsw))}
        htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
        rc, rk = EM.ref_cam(htr, fte, vis)
        ref = (rk * np.expm1(fte[f"{rc}_x"])).values
        for grp in ["all", hold[4:8]] + (["B/G/D"] if tgt in ("cam_B", "cam_G", "cam_D") else []):
            ok = ~np.isnan(ref)
            for n, p in c.items():
                a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - fte.y.values[ok]).sum(); a[1] += np.abs(ref[ok] - fte.y.values[ok]).sum()
    for g, d in acc.items():
        print(f"HIDDEN {g:6s}", {n: round(a / b, 4) for n, (a, b) in d.items()}, flush=True)


if __name__ == "__main__":
    run_hf()
    run_hidden()
