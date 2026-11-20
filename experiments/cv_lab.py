"""Cached CV folds for fast model experiments.

Folds: hold out each full training day (20260911, 20260912); train on every other released
recording (other train days + both test days' released rows), mirroring the submission setup.
Datasets are cached to data/cache/folds.pkl.

usage: python experiments/cv_lab.py [--rebuild]
"""
import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import train as T  # noqa: E402
from common import ROOT, TRAIN_CAMS, load, plaza_profile, wide  # noqa: E402
from features import forecast_rows, hidden_future_rows  # noqa: E402

CACHE = ROOT / "data" / "cache" / "folds.pkl"
TEST_NOWS = np.arange(682, 1230, 55)
HID_SETS = (["cam_B", "cam_G"], ["cam_D"])


def build_missing_rounds(W_all, rec, prof, recs, rounds):
    out = []
    for k in range(rounds):
        T.RNG = np.random.default_rng(100 + k)
        out.append(T.build_missing(W_all, rec, prof, recs))
    return pd.concat(out, ignore_index=True)


def build_folds(miss_rounds=6):
    tr, te, rec = load()
    W_tr = wide(tr, rec)
    W_te = wide(te[te.id.isna()], rec)
    W_all = {**W_tr, **W_te}
    folds = []
    for hold in T.FULL_TRAIN:
        print("building fold", hold, flush=True)
        trn = [r for r in W_all if r != hold]
        prof = plaza_profile({r: W_tr[r] for r in W_tr if r != hold})
        wd = T.weekday_of(rec, hold)
        Wh = W_all[hold]
        f = dict(hold=hold)
        f["fc_tr"] = T.build_forecast(W_all, rec, prof, trn)
        f["fc_te"] = forecast_rows(Wh, TEST_NOWS, list(Wh.columns), prof, wd)
        f["hid"] = {}
        for hid in HID_SETS:
            vis = [c for c in TRAIN_CAMS if c not in hid]
            for tgt in hid:
                htr = T.build_hidden(W_all, rec, prof, trn, tgt, vis)
                hte = T.build_hidden({hold: Wh}, rec, prof, [hold], tgt, vis)
                # reference: best single visible cam scaled (fit on training rows)
                best = (1e18, None, None)
                for v in vis:
                    raw = np.expm1(htr[f"{v}_x"])
                    ok = raw.notna()
                    k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
                    e = T.mae(k * raw[ok], htr.y[ok])
                    if e < best[0]:
                        best = (e, v, k)
                _, rc, rk = best
                hte["ref"] = rk * np.expm1(hte[f"{rc}_x"])
                hftr = T.build_hf(W_all, rec, prof, trn, tgt, vis)
                hfte = hidden_future_rows(Wh, tgt, vis, TEST_NOWS, prof, wd)
                hfte["ref"] = [rk * Wh[rc].get(t, np.nan) for t in hfte.now]
                f["hid"][(tuple(hid), tgt)] = dict(vis=vis, htr=htr, hte=hte, hftr=hftr, hfte=hfte)
        f["ms_tr"] = build_missing_rounds(W_all, rec, prof, trn, miss_rounds)
        T.RNG = np.random.default_rng(7)
        f["ms_te"] = build_missing_rounds({hold: Wh}, rec, prof, [hold], 2)
        folds.append(f)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(folds, fh)
    return folds


def get_folds(rebuild=False):
    if CACHE.exists() and not rebuild:
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return build_folds()


def ratio(p, y, ref):
    p, y, ref = map(np.asarray, (p, y, ref))
    ok = ~np.isnan(ref) & ~np.isnan(y)
    return T.mae(p[ok], y[ok]) / T.mae(ref[ok], y[ok])


def evaluate(folds, fc_fn, hid_fn, hf_fn, ms_fn, verbose=True):
    """each *_fn(train_df, test_df, extra) -> predictions in people units."""
    R = {k: [] for k in ["forecast", "hidden", "hidden-future", "missing"]}
    for f in folds:
        R["forecast"].append(ratio(fc_fn(f["fc_tr"], f["fc_te"]), f["fc_te"].y, f["fc_te"].ref))
        for (hid, tgt), d in f["hid"].items():
            R["hidden"].append(ratio(hid_fn(d["htr"], d["hte"], d["vis"]), d["hte"].y, d["hte"].ref))
            R["hidden-future"].append(ratio(hf_fn(d["hftr"], d["hfte"], d), d["hfte"].y, d["hfte"].ref))
        R["missing"].append(ratio(ms_fn(f["ms_tr"], f["ms_te"]), f["ms_te"].y, f["ms_te"].ref))
    s = {k: float(np.mean(v)) for k, v in R.items()}
    s["score"] = float(np.mean(list(s.values())))
    if verbose:
        print({k: round(v, 4) for k, v in s.items()}, flush=True)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    get_folds(a.rebuild)
    print("cached", CACHE)
