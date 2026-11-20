"""Dynamic factor model + Kalman smoother as a gap filler (feasibility on test-day simulated gaps)."""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
import train as T
from common import load, wide

tr, te, rec = load()
W = wide(te[te.id.isna()], rec)
for hold in W:
    w = W[hold].dropna(axis=1, how="all")
    tot = {"interp": [0], "dfm": [0], "dfm_resid_blend": [0]}
    for k in range(2):
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, 40)
        wb = w.copy()
        for c, s, e in eg:
            wb.loc[s:e, c] = np.nan
        X = np.log1p(wb).reset_index(drop=True)
        t0 = time.time()
        for nf in (1, 2):
            mod = DynamicFactorMQ(X, factors=nf, factor_orders=2, idiosyncratic_ar1=True)
            res = mod.fit(disp=False, maxiter=100)
            sm = res.get_prediction(information_set="smoothed").predicted_mean
            sm.index = wb.index
            key = f"dfm{nf}"
            tot.setdefault(key, [0])
            ip = wb.interpolate(limit_area="inside")
            for c, s, e in eg:
                y = w.loc[s:e, c].values; ok = ~np.isnan(y)
                pi = ip.loc[s:e, c].values
                pd_ = np.expm1(sm.loc[s:e, c].values)
                if k == 0 and nf == 1 and c == eg[0][0] and s == eg[0][1]:
                    pass
                tot[key][0] += np.abs(pd_[ok] - y[ok]).sum()
                if nf == 1:
                    tot["interp"][0] += np.abs(pi[ok] - y[ok]).sum()
        print(hold, k, "fit secs", round(time.time() - t0, 1), flush=True)
    b = tot["interp"][0]
    print(hold, {n: round(v[0] / b, 4) for n, v in tot.items() if v[0]})
