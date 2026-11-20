"""SPIKE (throwaway), item-3 gate 1: a TabPFN forecaster trained on the WINDOW LEVEL (log of the mean of the next 15
minutes, one row per (recording, now, camera)) instead of 15 per-minute rows. The error budget says the 15-minute level
is nearly all of the forecast error (G1-G3). Judged on the 4 Saturday tests (Sat-19 fold, copies B, D, F) and the Fri-18
fold, against the per-minute TabPFN built the same way here (production-like: FC_FEATS, 10k context) and the bank's
production columns.

  per_min   TabPFN v2 on per-minute rows (log1p y), predict each minute           (production-like)
  window    TabPFN v2 on one row per window (log1p mean y), predict a flat level
  shaped    per_min shifted so its window mean (in log) equals the window model's   (level from window, shape from per_min)
Context: every other recording's windows (never the test recording), rows <= now only.
  python experiments/exp_window_tabpfn.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import train as T  # noqa: E402
from common import plaza_profile, wide  # noqa: E402
from exp_d_specialist import tabpfn_version  # noqa: E402
from features import FC_FEATS, forecast_rows  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402

TESTS = {  # name -> (raw folder, test recording, bank copy)
    "Sat19": (ROOT / "data" / "raw", "20260919_1100", "20260919_1100"),
    "B": (ROOT / "data" / "replica" / "B" / "raw", "20260912_1100", "B"),
    "D": (ROOT / "data" / "replica" / "D" / "raw", "20260912_1100", "D"),
    "F": (ROOT / "data" / "replica" / "F" / "raw", "20260912_1100", "F"),
    "Fri18": (ROOT / "data" / "raw", "20260918_1100", "20260918_1100"),
}
WIN_FEATS = [f for f in FC_FEATS if f not in ("h", "p_tgt", "p_d", "p_d10")]  # window-level: no per-minute horizon terms


def tables(raw, test_rec):
    tr, te, rec = (pd.read_csv(raw / f) for f in ("train.csv", "test.csv", "recordings.csv"))
    W_tr = wide(tr[tr.recording != test_rec], rec)
    rel = te[te.id.isna()]
    W_rel = wide(rel, rec)
    W_te = W_rel[test_rec]
    for r, w in W_rel.items():
        if r != test_rec:
            W_tr.setdefault(r, w)
    return W_tr, W_te, rec


def build(name, step=3):
    raw, test_rec, copy = TESTS[name]
    W_tr, W_te, rec = tables(raw, test_rec)
    prof = plaza_profile(W_tr)
    trn = T.build_forecast(W_tr, rec, prof, list(W_tr), step=step)
    trn = trn[trn.y.notna()]
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[(b["copy"] == copy) & (b.kind == "forecast")].dropna(subset=["y", "ref"]).drop_duplicates(["now", "cam", "h"])
    wd = T.weekday_of(rec, test_rec)
    tst = []
    for now in sorted(b.now.astype(int).unique()):
        Wn = W_te.copy()
        Wn.loc[Wn.index > now, :] = np.nan
        tst.append(forecast_rows(Wn, [now], list(W_te.columns), prof, wd, with_target=False))
    tst = pd.concat(tst, ignore_index=True)
    tst = tst.set_index(["now", "cam", "h"]).reindex(list(zip(b.now.astype(int), b.cam, b.h.astype(int)))).reset_index()
    ok = tst[FC_FEATS].notna().any(axis=1).values
    print(f"{name}: train rows {len(trn)} ({trn.groupby(['rec', 'now', 'cam']).ngroups} windows) from {trn.rec.nunique()} "
          f"recordings; test rows {int(ok.sum())}/{len(b)}", flush=True)
    return trn, tst[ok].reset_index(drop=True), b[ok].reset_index(drop=True)


def windows(df, with_target=True):
    """one row per (rec, now, cam): the h=1 row's features; target = log1p(mean y over the window)."""
    keys = [k for k in ("rec", "now", "cam") if k in df.columns]
    g = df.groupby(keys, sort=False)
    first = g.first().reset_index()
    if with_target:
        first["y_win"] = np.log1p(g.y.mean().values)
    return first


def main():
    rows, t0 = [], time.time()
    for name in TESTS:
        trn, tst, b = build(name)
        den = np.abs(b.ref - b.y).sum()
        sc = lambda p: np.abs(p - b.y.values).sum() / den
        # per-minute
        lp = tabpfn_version(trn[FC_FEATS].values.astype("float32"), np.log1p(trn.y.values).astype("float32"),
                            tst[FC_FEATS].values.astype("float32"), ModelVersion.V2)
        p_min = np.clip(np.expm1(lp), 0, None)
        # window level
        wtr, wte = windows(trn), windows(tst, with_target=False)
        lw = tabpfn_version(wtr[WIN_FEATS].values.astype("float32"), wtr.y_win.values.astype("float32"),
                            wte[WIN_FEATS].values.astype("float32"), ModelVersion.V2)
        lvl = pd.Series(lw, index=pd.MultiIndex.from_frame(wte[["now", "cam"]]))
        key = pd.MultiIndex.from_frame(tst[["now", "cam"]])
        p_win = np.clip(np.expm1(lvl.reindex(key).values), 0, None)
        # shaped: per-minute shape, window level
        lm = pd.Series(lp).groupby([tst.now.values, tst.cam.values]).transform("mean").values
        p_shaped = np.clip(np.expm1(lp - lm + lvl.reindex(key).values), 0, None)
        res = {"bank tabpfn_v2": sc(b.tabpfn_v2.values), "per_min": sc(p_min), "window": sc(p_win), "shaped": sc(p_shaped),
               "per_min+window /2": sc((p_min + p_win) / 2)}
        rows.append({"test": name, **res})
        print(f"  {name:6s}", {k: round(v, 4) for k, v in res.items()}, f"({time.time() - t0:.0f}s)", flush=True)
        np.save(ROOT / "logs" / f"wintab_{name}.npy", np.c_[p_min, p_win, p_shaped])
    R = pd.DataFrame(rows).set_index("test")
    R.loc["Saturday mean"] = R.loc[["Sat19", "B", "D", "F"]].mean()
    print("\n" + R.round(4).to_string())
    R.to_csv(ROOT / "logs" / "window_tabpfn.csv")


if __name__ == "__main__":
    main()
