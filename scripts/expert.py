"""Gated expert over the base models, evaluated leave-one-day-out on the validation bank (4 honest days).

  (a) fixed   : one simplex weight vector per kind (grid 0.1), fit on 3 days      -- the current approach, tuned
  (b) gated   : a weight vector per context bin (e.g. camera group x horizon), shrunk toward the kind's global
                weights; bins use only context known at test time (no labels, no reference)
  (c) stacker : small L1 LightGBM on each model's log-ratio to the reference + context -> log correction

  python scripts/expert.py
"""
import itertools
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from error_analysis import BLENDS, MODELS  # noqa: E402

CACHE = ROOT / "data" / "cache"
DAYS = ["20260911_1100", "20260912_1100", "20260918_1100", "20260919_1100"]


def bins(g, kind):
    """context bins known at test time (the reference is computable from released rows: last value / interpolation /
    scaled best visible camera), chosen from the error analysis: level, camera group, prayer phase, gap length."""
    lvl = pd.cut(g.ref, [-1, 40, 150, 1e9], labels=["lo", "mid", "hi"]).astype(str)
    post = np.where((g.pr_since >= 15) & (g.pr_since < 45), "post", "other")
    if kind == "forecast":
        return g.cam_grp + "|" + lvl + "|" + post
    if kind == "hidden-future":
        return "h" + pd.cut(g.h, [0, 5, 10, 15], labels=["1-5", "6-10", "11-15"]).astype(str)
    if kind == "missing":
        return g.cam_grp + "|L" + pd.cut(g.glen, [0, 10, 25], labels=["<=10", "11+"]).astype(str)
    return pd.Series(post, index=g.index)


SIMPLEX = {}


def simplex(k):
    if k not in SIMPLEX:
        steps = np.round(np.arange(0, 1.01, 0.1), 2)
        SIMPLEX[k] = np.array([w for w in itertools.product(steps, repeat=k) if abs(sum(w) - 1) < 1e-6])
    return SIMPLEX[k]


def fit_weights(P, y, prior=None, lam=0.0, scale=1.0):
    """argmin over the simplex grid of sum|P w - y| + lam * scale * n * |w - prior|_1"""
    S = simplex(P.shape[1])
    err = np.abs(P @ S.T - y[:, None]).sum(0)
    if prior is not None and lam > 0:
        err = err + lam * scale * len(y) * np.abs(S - prior).sum(1)
    return S[int(np.argmin(err))]


def stack_feats(g, kind, cols):
    X = pd.DataFrame({f"z_{c}": np.log1p(g[c].clip(lower=0)) - g.lref for c in cols})
    X["lref"] = g.lref.values
    for c in ("pr_since", "pr_until", "pr_near"):
        X[c] = g[c].values
    X["im"] = (g.cam_grp == "I-M").astype(int).values
    X["sat"] = (g.weekday == "Sat").astype(int).values
    if kind in ("forecast", "hidden-future"):
        X["h"] = g.h.values
    if kind == "missing":
        X["glen"] = g.glen.values
        X["edge"] = np.minimum(g.pos, g.glen - 1 - g.pos).values
    return X


def lodo(b, kind, lams=(0.0, 0.02, 0.1)):
    cols = MODELS[kind]
    g = b[b.kind == kind].dropna(subset=cols).copy()
    if kind in ("hidden", "hidden-future"):
        g = g[g.cam.isin(["cam_B", "cam_G", "cam_D"])]
    g["bin"] = bins(g, kind).values
    out = {k: np.full(len(g), np.nan) for k in ["fixed"] + [f"gated l{l}" for l in lams] + ["stacker", "stacker+fixed"]}
    for name, w in BLENDS[kind].items():
        out[name] = sum(wi * g[c].values for c, wi in w.items())
    for d in DAYS:
        te = (g.day == d).values
        if not te.any():
            continue
        tr = ~te
        P, y = g[cols].values, g.y.values
        wg = fit_weights(P[tr], y[tr])
        out["fixed"][te] = P[te] @ wg
        scale = g.refabs[tr].mean()
        for lam in lams:
            pred = P[te] @ wg
            for bn in np.unique(g.bin[te]):
                mtr, mte = tr & (g.bin == bn).values, te & (g.bin == bn).values
                if mtr.sum() < 30:
                    continue
                wb = fit_weights(P[mtr], y[mtr], wg, lam, scale)
                pred[(g.bin[te] == bn).values] = P[mte] @ wb
            out[f"gated l{lam}"][te] = pred
        X = stack_feats(g, kind, cols)
        target = np.log1p(g.y) - g.lref
        m = lgb.train(dict(objective="l1", learning_rate=0.03, num_leaves=7, min_data_in_leaf=100, feature_fraction=0.8,
                           bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=0),
                      lgb.Dataset(X[tr], target[tr]), 300)
        st = np.expm1(g.lref.values[te] + m.predict(X[te]))
        out["stacker"][te] = st
        out["stacker+fixed"][te] = 0.5 * st + 0.5 * out["fixed"][te]
    res = {}
    for k, p in out.items():
        r = {"pooled": np.abs(p - g.y).sum() / g.refabs.sum()}
        for d in DAYS:
            mm = (g.day == d).values
            if mm.any():
                r[d[4:8]] = np.abs(p[mm] - g.y.values[mm]).sum() / g.refabs.values[mm].sum()
        res[k] = r
    return pd.DataFrame(res).T.round(4)


if __name__ == "__main__":
    b = pd.read_pickle(CACHE / "bank.pkl")
    for kind in MODELS:
        print(f"\n=== {kind}: leave-one-day-out (0911/0912 = replica days, 0918/0919 = test-day folds)")
        print(lodo(b, kind).to_string())
