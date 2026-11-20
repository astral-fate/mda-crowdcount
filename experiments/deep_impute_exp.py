"""Deep imputers vs interpolation vs LightGBM on simulated 5-20 min gaps, with an overfitting check.

Folds = the two test recordings. For fold r the deep model trains on every other recording; we score
  held-out : simulated gaps in r (honest)
  in-sample: simulated gaps in recordings the model trained on (20260911, 20260912, other test day)
A large in-sample vs held-out gap = overfitting.

  python experiments/deep_impute_exp.py build
  modal run modal_app/deep_impute.py --payload data/cache/deep_impute_payload.pkl --out data/cache/deep_impute_pred.pkl
  python experiments/deep_impute_exp.py eval
"""
import pickle
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lowrank  # noqa: E402
import train as T  # noqa: E402
from common import ALL_CAMS, ROOT, load, plaza_profile, wide  # noqa: E402
from features import MS_FEATS, missing_rows  # noqa: E402

CACHE = ROOT / "data" / "cache"
TEST = ["20260918_1100", "20260919_1100"]
INSAMPLE = ["20260911_1100", "20260912_1100"]
L, STRIDE, ROUNDS = 60, 10, 3


def data():
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    W = {r: w.reindex(columns=ALL_CAMS) for r, w in W.items()}
    return W, rec, plaza_profile(wide(tr, rec))


def gaps_for(w, k):
    T.RNG = np.random.default_rng(100 + k)
    return T.simulate_gaps(w, 300)


def build():
    W, rec, _ = data()
    P = {}
    for fold in TEST:
        others = [r for r in W if r != fold]
        Z = np.concatenate([np.log1p(W[r].values) for r in others])
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0)
        mu, sd = np.where(np.isnan(mu), 0, mu), np.where(np.isnan(sd) | (sd < 1e-3), 1, sd)
        wins = []
        for r in others:
            z = (np.log1p(W[r].values) - mu) / sd
            for s in range(0, len(z) - L + 1, STRIDE):
                wins.append(z[s:s + L])
        ev = {}
        for r in [fold] + INSAMPLE + [t for t in TEST if t != fold]:
            for k in range(ROUNDS):
                wb = W[r].copy()
                for c, s, e in gaps_for(W[r].dropna(axis=1, how="all"), k):
                    wb.loc[s:e, c] = np.nan
                ev[f"{r}|{k}"] = ((np.log1p(wb.values) - mu) / sd).astype("float32")
        P[fold] = dict(train=np.stack(wins).astype("float32"), eval=ev, mu=mu, sd=sd)
        print(fold, "train windows", len(wins), "eval mats", len(ev))
    pickle.dump(P, open(CACHE / "deep_impute_payload.pkl", "wb"))


def evaluate(pred_path=CACHE / "deep_impute_pred.pkl"):
    W, rec, prof = data()
    P = pickle.load(open(CACHE / "deep_impute_payload.pkl", "rb"))
    R = pickle.load(open(pred_path, "rb"))
    # LightGBM gap model trained per fold on every other recording (as in the pipeline)
    tr_rows = {}
    for r, w in W.items():
        w2 = w.dropna(axis=1, how="all")
        parts = []
        for k in range(T.MISS_ROUNDS):
            T.RNG = np.random.default_rng(100 + k)
            parts.append(T.build_missing({r: w2}, rec, prof, [r]))
        tr_rows[r] = pd.concat(parts, ignore_index=True)
    res = []
    for fold in TEST:
        others = [r for r in W if r != fold]
        trn = pd.concat([tr_rows[r] for r in others])
        gbm = lgb.train(dict(T.PARAMS, **T.SMALL["lgb"]), lgb.Dataset(trn[MS_FEATS], np.log1p(trn.y) - trn.lref),
                        T.SMALL["rounds"])
        mu, sd = P[fold]["mu"], P[fold]["sd"]
        for key in P[fold]["eval"]:
            r, k = key.split("|")
            w = W[r].dropna(axis=1, how="all")
            gaps = gaps_for(w, int(k))
            wb = w.copy()
            for c, s, e in gaps:
                wb.loc[s:e, c] = np.nan
            d = missing_rows(wb, gaps, prof, T.weekday_of(rec, r), truth=w, LR=lowrank.complete(wb))
            d = d[d.y.notna() & d.ref.notna()].copy()
            d["gbm"] = np.expm1(d.lref + T.MISS_SHRINK * gbm.predict(d[MS_FEATS]))
            ci = {c: i for i, c in enumerate(ALL_CAMS)}
            ii = W[r].index.get_indexer(d.minute_of_day)
            for mname, mats in R[fold].items():
                Z = mats[key]
                d[mname] = np.expm1(Z[ii, [ci[c] for c in d.cam]] * sd[[ci[c] for c in d.cam]] + mu[[ci[c] for c in d.cam]])
            d["split"] = "held-out" if r == fold else "in-sample"
            d["fold"] = fold
            res.append(d)
    d = pd.concat(res)
    models = [m for m in ("SAITS", "BRITS", "ImputeFormer") if m in d]
    for m in models:
        d[f"{m}+gbm"] = 0.5 * d[m] + 0.5 * d.gbm
    cols = ["gbm"] + models + [f"{m}+gbm" for m in models]
    print("ratio vs linear interpolation (lower is better; 1 = interpolation)")
    for sp, g in d.groupby("split"):
        base = np.abs(g.ref - g.y).sum()
        print(f"  {sp:10s}", {c: round(np.abs(g[c] - g.y).sum() / base, 4) for c in cols})
    for f, g in d[d.split == "held-out"].groupby("fold"):
        base = np.abs(g.ref - g.y).sum()
        print(f"  held-out {f}", {c: round(np.abs(g[c] - g.y).sum() / base, 4) for c in cols})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
