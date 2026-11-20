"""Low-rank matrix completion (soft-impute style, hard rank) of a minutes x cameras table in log space.
Used as an extra signal for the missing-gap model (lit: BKMF / LATC low-rank completion)."""
import numpy as np
import pandas as pd


def complete(W: pd.DataFrame, rank: int = 3, iters: int = 60) -> pd.DataFrame:
    X = np.log1p(W.values.astype(float))
    M = ~np.isnan(X)
    if M.sum() == 0:
        return pd.DataFrame(np.nan, index=W.index, columns=W.columns)
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0, mu)
    Z = np.where(M, X, mu)
    k = min(rank, min(Z.shape) - 1)
    for _ in range(iters):
        c = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - c, full_matrices=False)
        L = (U[:, :k] * s[:k]) @ Vt[:k] + c
        Z = np.where(M, X, L)
    out = pd.DataFrame(L, index=W.index, columns=W.columns)
    out.loc[:, ~M.any(0)] = np.nan  # camera with no data at all: no estimate
    return out
