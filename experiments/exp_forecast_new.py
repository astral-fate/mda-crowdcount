"""Forecast: (a) same-day online bias correction from errors already observable at `now`;
(b) prayer-phase analog forecaster (Periodic-CRN idea). Test-day folds."""
import sys, warnings
from datetime import date
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import load, wide
from features import FC_FEATS, DAYINFO
from prayer import prayer_times, NAMES

rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
for r in W: T.weekday_of(rec, r)
PT = {r: np.array([prayer_times(date.fromisoformat(DAYINFO[r][0]))[n] for n in NAMES]) for r in W}
LW = {r: np.log1p(W[r]) for r in W}

out = []
for hold in rows["test_recs"]:
    others = [r for r in rows["recs"] if r != hold]
    trn = pd.concat([rows["fc"][r] for r in others])
    m = lgb.train(dict(T.PARAMS, **T.BIG["lgb"]), lgb.Dataset(trn[FC_FEATS], np.log1p(trn.y) - trn.lref), T.BIG["rounds"])
    d = rows["fc"][hold].copy()                      # every now (needed for the online errors)
    d["lp"] = d.lref + m.predict(d[FC_FEATS])       # log prediction
    d["err"] = np.log1p(d.y) - d.lp
    d["tgt"] = d.now + d.h
    ev = d[(d.now - d.now.min()) % C.EVAL_STEP == 0].copy()
    # (a) online bias: errors of forecasts whose target minute <= now, made within the last 60 min, same cam
    E = d[["cam", "now", "tgt", "err", "h"]]
    bias = {}
    for (cam, now), _ in ev.groupby(["cam", "now"]):
        e = E[(E.cam == cam) & (E.tgt <= now) & (E.now >= now - 60)]
        bias[(cam, now)] = (e.err.median() if len(e) >= 20 else 0.0, len(e))
    ev["bias"] = [bias[(c, n)][0] for c, n in zip(ev.cam, ev.now)]
    # (b) analog: same cam on other days, aligned on nearest prayer at the target time
    an = []
    for row in ev.itertuples():
        k = int(np.argmin(np.abs(row.tgt - PT[hold])))
        lv_now = np.nanmean(LW[hold][row.cam].loc[row.now - 2: row.now].values)
        ratios = []
        for o in [x for x in W if x != hold and row.cam in W[x].columns]:
            shift = int(round(PT[o][k] - PT[hold][k]))
            t0 = row.now + shift
            s = LW[o][row.cam]
            if t0 - 2 < s.index.min() or t0 + row.h > s.index.max():
                continue
            a0 = np.nanmean(s.loc[t0 - 2: t0].values); a1 = s.get(t0 + row.h, np.nan)
            if np.isfinite(a0) and np.isfinite(a1):
                ratios.append(a1 - a0)
        an.append(lv_now + np.median(ratios) if ratios else np.nan)
    ev["an"] = an
    ev["rec"] = hold
    out.append(ev)
    print("fold", hold, flush=True)
d = pd.concat(out)
d = d[d.ref.notna()]
base = np.abs(d.ref - d.y).sum()
def R(p): return round(np.abs(np.where(np.isfinite(p), p, d.ref) - d.y).sum() / base, 4)
g = np.expm1(d.lp)
print("gbm", R(g), "| analog alone", R(np.expm1(d.an)), "| analog coverage", round(d.an.notna().mean(), 3))
for a in (0.25, 0.5, 0.75, 1.0):
    print(f"online bias alpha {a}", R(np.expm1(d.lp + a * d.bias)))
for w in (0.1, 0.2, 0.3):
    print(f"gbm+{w} analog", R(np.expm1((1 - w) * d.lp + w * d.an.fillna(d.lp))))
d.to_pickle(C.CACHE.parent / "exp_forecast_new.pkl")
