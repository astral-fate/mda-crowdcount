"""Same-day (transductive) training for missing gaps. Rules: missing holes may use the whole released
table, and models may be trained on any released row. Eval gaps are blanked first, so their truth never
reaches training."""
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
EVAL_ROUNDS, EVAL_GAPS, SD_ROUNDS = 8, 40, 6

acc = {}
for hold in rows["test_recs"]:
    wd = T.weekday_of(rec, hold)
    others = pd.concat([rows["ms"][r] for r in rows["recs"] if r != hold])
    base_m = lgb.train(P, lgb.Dataset(others[MS_FEATS], np.log1p(others.y) - others.lref,
                                      weight=np.sqrt(others.ref + 1)), T.SMALL["rounds"])
    for k in range(EVAL_ROUNDS):
        w = W[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, EVAL_GAPS)
        wb = w.copy()
        for c, s, e in eg:
            wb.loc[s:e, c] = np.nan
        ev = missing_rows(wb, eg, prof, wd, truth=w, LR=lowrank.complete(wb))
        ev = ev[ev.y.notna() & ev.ref.notna()]
        # same-day training gaps simulated on the eval-blanked table (eval truth not visible)
        sd = []
        for j in range(SD_ROUNDS):
            T.RNG = np.random.default_rng(5000 + 10 * k + j)
            g2 = T.simulate_gaps(wb, 150)
            wb2 = wb.copy()
            for c, s, e in g2:
                wb2.loc[s:e, c] = np.nan
            d = missing_rows(wb2, g2, prof, wd, truth=wb, LR=lowrank.complete(wb2))
            sd.append(d[d.y.notna() & d.ref.notna()])
        sd = pd.concat(sd)
        preds = {"interp": ev.ref.values,
                 "others": np.expm1(ev.lref + T.MISS_SHRINK * base_m.predict(ev[MS_FEATS])).values}
        for name, mult, shrink in (("others+sameday x1", 1, 0.5), ("others+sameday x3", 3, 0.5),
                                   ("others+sameday x3 shrink.8", 3, 0.8), ("sameday only", None, 0.5)):
            d = sd if mult is None else pd.concat([others, sd])
            wts = np.sqrt(d.ref + 1).values
            if mult is not None:
                wts = wts * np.r_[np.ones(len(others)), np.full(len(sd), mult)]
            m = lgb.train(P, lgb.Dataset(d[MS_FEATS], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            preds[name] = np.expm1(ev.lref + shrink * m.predict(ev[MS_FEATS])).values
        for name, p in preds.items():
            a = acc.setdefault(name, [0, 0])
            a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
    print("done", hold, {n: round(a / b, 4) for n, (a, b) in acc.items()}, flush=True)
print("FINAL", {n: round(a / b, 4) for n, (a, b) in acc.items()})
