"""Missing gaps: how much same-day simulated data? (x3 weight, no shrink; test-day folds, ~40 eval gaps/round)."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import lowrank
import train as T
import cv2 as C
from common import load, plaza_profile, wide
from features import MS_FEATS, missing_rows

rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))
P = dict(T.PARAMS, **T.SMALL["lgb"])
CFGS = [(6, 150), (12, 150), (6, 300), (12, 300)]
acc = {}
for hold in rows["test_recs"]:
    wd = T.weekday_of(rec, hold)
    others = pd.concat([rows["ms"][r] for r in rows["recs"] if r != hold])
    wo = np.sqrt(others.ref + 1).values
    for k in range(8):
        w = W[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, 40)
        wb = w.copy()
        for c, s, e in eg:
            wb.loc[s:e, c] = np.nan
        ev = missing_rows(wb, eg, prof, wd, truth=w, LR=lowrank.complete(wb))
        ev = ev[ev.y.notna() & ev.ref.notna()]
        pool = {}
        for j in range(12):
            for n in (150, 300):
                T.RNG = np.random.default_rng(5000 + 100 * k + 10 * j + n)
                g2 = T.simulate_gaps(wb, n)
                wb2 = wb.copy()
                for c, s, e in g2:
                    wb2.loc[s:e, c] = np.nan
                d = missing_rows(wb2, g2, prof, wd, truth=wb, LR=lowrank.complete(wb2))
                pool[(j, n)] = d[d.y.notna() & d.ref.notna()]
        for R_, n in CFGS:
            sd = pd.concat([pool[(j, n)] for j in range(R_)])
            d = pd.concat([others, sd])
            wts = np.r_[wo, 3 * np.sqrt(sd.ref + 1).values]
            m = lgb.train(P, lgb.Dataset(d[MS_FEATS], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            p = np.expm1(ev.lref + m.predict(ev[MS_FEATS])).values
            a = acc.setdefault((R_, n), [0, 0])
            a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
    print("fold", hold, {f"{r}x{n}": round(a / b, 4) for (r, n), (a, b) in acc.items()}, flush=True)
