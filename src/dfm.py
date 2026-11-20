"""Dynamic factor model + Kalman smoother (statsmodels DynamicFactorMQ) for one recording's camera table.
Returns smoothed log1p estimates for every camera and minute, using both sides of any gap and all cameras.
Used as an extra signal for the missing-gap model (classical state-space gap filling)."""
import warnings

import numpy as np
import pandas as pd


def smooth(W: pd.DataFrame, factors: int = 2) -> pd.DataFrame:
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    cols = [c for c in W.columns if W[c].notna().sum() >= 60]
    out = pd.DataFrame(np.nan, index=W.index, columns=W.columns)
    if len(cols) < 3:
        return out
    X = np.log1p(W[cols]).reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = DynamicFactorMQ(X, factors=factors, factor_orders=2, idiosyncratic_ar1=True).fit(disp=False, maxiter=100)
            sm = res.get_prediction(information_set="smoothed").predicted_mean
        except Exception as exc:  # numerical failure on a degenerate table: no signal rather than a crash
            print(f"  dfm failed ({type(exc).__name__}); feature left empty", flush=True)
            return out
    out.loc[:, cols] = sm.values
    return out
