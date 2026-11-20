"""Missing gaps: does the dynamic-factor-model (Kalman smoother) signal help the GBM gap model?
Same realistic protocol as exp_missing_v2.py, smaller: 2 eval rounds x ~40 gaps, same-day 6x300, others 3 rounds."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import dfm
import lowrank
import train as T
from common import load, plaza_profile, wide
from features import MS_DFM, MS_FEATS_V2, missing_rows

TEST = ["20260918_1100", "20260919_1100"]
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))
P = dict(T.PARAMS, **T.SMALL["lgb"])


def rows_for(w_true, w_blank, gaps, r):
    d = missing_rows(w_blank, gaps, prof, T.weekday_of(rec, r), truth=w_true,
                     LR=lowrank.complete(w_blank), DFM=dfm.smooth(w_blank))
    return d[d.y.notna() & d.ref.notna()]


def sim(w, n, seed):
    T.RNG = np.random.default_rng(seed)
    g = T.simulate_gaps(w, n)
    wb = w.copy()
    for c, s, e in g:
        wb.loc[s:e, c] = np.nan
    return g, wb


others_by = {}
for r, w in W.items():
    w = w.dropna(axis=1, how="all")
    others_by[r] = pd.concat([rows_for(w, *reversed(sim(w, 300, 100 + k)), r) for k in range(3)], ignore_index=True)
    print("  others", r, len(others_by[r]), flush=True)

acc = {}
for hold in TEST:
    others = pd.concat([others_by[r] for r in W if r != hold], ignore_index=True)
    w = W[hold].dropna(axis=1, how="all")
    for k in range(2):
        eg, wb = sim(w, 40, 900 + k)
        ev = rows_for(w, wb, eg, hold)
        sd = []
        for j in range(6):
            g2, wb2 = sim(wb, 300, 5000 + 100 * k + j)
            sd.append(rows_for(wb, wb2, g2, hold))
        sd = pd.concat(sd, ignore_index=True)
        d = pd.concat([others, sd], ignore_index=True)
        wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        for name, feats in (("+corr", MS_FEATS_V2), ("+corr+dfm", MS_FEATS_V2 + MS_DFM)):
            m = lgb.train(P, lgb.Dataset(d[feats], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            p = np.expm1(ev.lref + m.predict(ev[feats])).values
            a = acc.setdefault(name, [0, 0])
            a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
        p = np.expm1(ev.lref + ev.dfm_dev.fillna(0)).values
        a = acc.setdefault("dfm alone", [0, 0])
        a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
        print("  ", hold, k, {n: round(a / b, 4) for n, (a, b) in acc.items()}, flush=True)
print("FINAL", {n: round(a / b, 4) for n, (a, b) in acc.items()})
