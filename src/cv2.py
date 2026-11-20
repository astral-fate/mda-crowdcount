"""Stronger validation: 8 folds (each train recording + each test recording's released rows held out),
dense forecast nows, hidden-camera scenarios for every camera A-H, pooled per-kind MAE ratios.

Rows are built once per recording and cached (data/cache/cv2_rows.pkl). One plaza profile (from the
training recordings) is shared by all folds; this leaks a little for train-recording folds but applies
equally to every variant, so comparisons stay fair.

usage: python src/cv2.py [--rebuild] [--variant v3|v4|...]
"""
import argparse
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
from common import ROOT, TRAIN_CAMS, load, plaza_profile, wide  # noqa: E402
from features import (FC_FEATS, MS_FEATS, forecast_rows, hidden_feats, hidden_future_feats,  # noqa: E402
                      hidden_future_rows, hidden_rows)

CACHE = ROOT / "data" / "cache" / "cv2_rows.pkl"
EVAL_STEP = 7          # forecast / hidden-future eval nows every 7 minutes
SCEN = [(("cam_B", "cam_G"), "cam_B"), (("cam_B", "cam_G"), "cam_G"), (("cam_D",), "cam_D")] + \
       [((c,), c) for c in ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"]]


def build():
    tr, te, rec = load()
    W_tr = wide(tr, rec)
    W_te = wide(te[te.id.isna()], rec)
    W = {**W_tr, **W_te}
    prof = plaza_profile(W_tr)
    rows = dict(fc={}, ms={}, hid={}, hf={}, ref={})
    for r, w in W.items():
        t0 = time.time()
        wd = T.weekday_of(rec, r)
        rows["fc"][r] = forecast_rows(w, w.index.values[15:], list(w.columns), prof, wd)
        parts = []
        for k in range(T.MISS_ROUNDS):
            T.RNG = np.random.default_rng(100 + k)
            parts.append(T.build_missing({r: w}, rec, prof, [r]))
        rows["ms"][r] = pd.concat(parts, ignore_index=True)
        for hid, tgt in SCEN:
            if tgt not in w.columns or w[tgt].notna().sum() < 50:
                continue
            vis = [c for c in TRAIN_CAMS if c not in hid]
            h = hidden_rows(w, tgt, vis, prof, wd)
            rows["hid"][(r, hid, tgt)] = h[h.y.notna()]
            rows["hf"][(r, hid, tgt)] = hidden_future_rows(w, tgt, vis, w.index.values[10:], prof, wd)
        print(f"  rows {r} {time.time() - t0:.0f}s", flush=True)
    rows["recs"] = list(W)
    rows["test_recs"] = list(W_te)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(rows, fh)
    return rows


def get_rows(rebuild=False):
    if CACHE.exists() and not rebuild:
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return build()


# ------------------------------------------------------------------ model specs
def lgb_fn(cfg, seeds=(0,)):
    def f(X, y, Xt):
        return np.mean([lgb.train(dict(T.PARAMS, **cfg["lgb"], seed=s, bagging_seed=s, feature_fraction_seed=s),
                                  lgb.Dataset(X, y), cfg["rounds"]).predict(Xt) for s in seeds], 0)
    return f


def ens_fn(cfg, seeds=(0, 1, 2), w=0.5):
    lf = lgb_fn(cfg, seeds)

    def f(X, y, Xt):
        c = CatBoostRegressor(loss_function="MAE", iterations=cfg["cat_iter"], learning_rate=0.05,
                              depth=cfg["cat_depth"], verbose=0, random_seed=0, thread_count=-1)
        c.fit(X, y)
        return w * lf(X, y, Xt) + (1 - w) * c.predict(Xt)
    return f


V3 = dict(lgb=dict(num_leaves=31, min_data_in_leaf=40, learning_rate=0.03), rounds=600)
V3S = dict(lgb=dict(num_leaves=31, min_data_in_leaf=40, learning_rate=0.03), rounds=500)
VARIANTS = {
    "v3": dict(fc=lgb_fn(V3), small=lgb_fn(V3S), ms=lgb_fn(dict(V3, rounds=400))),
    "v4lgb": dict(fc=lgb_fn(T.BIG), small=lgb_fn(T.SMALL), ms=lgb_fn(T.SMALL)),
    "v4": dict(fc=ens_fn(T.BIG), small=ens_fn(T.SMALL), ms=ens_fn(T.SMALL)),
}


# ------------------------------------------------------------------ evaluation
def _acc(acc, kind, grp, p, y, ref):
    p, y, ref = map(lambda a: np.asarray(a, float), (p, y, ref))
    ok = ~np.isnan(y) & ~np.isnan(ref) & ~np.isnan(p)
    a = acc.setdefault((kind, grp), [0.0, 0.0, 0])
    a[0] += np.abs(p[ok] - y[ok]).sum()
    a[1] += np.abs(ref[ok] - y[ok]).sum()
    a[2] += int(ok.sum())


def run(rows, spec, kinds=("forecast", "hidden", "hidden-future", "missing"), folds=None, verbose=True):
    acc = {}
    recs = folds or rows["recs"]
    for hold in recs:
        grp = "test" if hold in rows["test_recs"] else "train"
        others = [r for r in rows["recs"] if r != hold]
        if "forecast" in kinds:
            trn = pd.concat([rows["fc"][r] for r in others])
            te = rows["fc"][hold]
            te = te[(te.now - te.now.min()) % EVAL_STEP == 0]
            p = np.expm1(te.lref + spec["fc"](trn[FC_FEATS], np.log1p(trn.y) - trn.lref, te[FC_FEATS]))
            _acc(acc, "forecast", grp, p, te.y, te.ref)
        if "missing" in kinds:
            trn = pd.concat([rows["ms"][r] for r in others])
            te = rows["ms"][hold]
            p = np.expm1(te.lref + spec["ms"](trn[MS_FEATS], np.log1p(trn.y) - trn.lref, te[MS_FEATS]))
            _acc(acc, "missing", grp, p, te.y, te.ref)
        for hid, tgt in SCEN:
            if (hold, hid, tgt) not in rows["hid"]:
                continue
            vis = [c for c in TRAIN_CAMS if c not in hid]
            htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
            hte = rows["hid"][(hold, hid, tgt)]
            # reference: best single visible camera, scaled, chosen on the training rows
            best = (1e18, None, 1.0)
            for v in vis:
                if hte[f"{v}_x"].notna().mean() < 0.5:  # must be visible on the held-out day (as in the real reference)
                    continue
                raw = np.expm1(htr[f"{v}_x"])
                ok = raw.notna()
                if ok.sum() < 50:
                    continue
                k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
                e = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
                if e < best[0]:
                    best = (e, v, k)
            _, rc, rk = best
            if "hidden" in kinds:
                f = hidden_feats(vis)
                p = np.expm1(spec["small"](htr[f], np.log1p(htr.y), hte[f]))
                _acc(acc, "hidden", grp, p, hte.y, rk * np.expm1(hte[f"{rc}_x"]))
            if "hidden-future" in kinds:
                f = hidden_future_feats(vis)
                ftr = pd.concat([rows["hf"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hf"]])
                fte = rows["hf"][(hold, hid, tgt)]
                fte = fte[(fte.now - fte.now.min()) % EVAL_STEP == 0]
                p = np.expm1(spec["small"](ftr[f], np.log1p(ftr.y), fte[f]))
                wv = hte.set_index("tod")[f"{rc}_x"]
                ref = rk * np.expm1(wv.reindex(fte.now).values)
                _acc(acc, "hidden-future", grp, p, fte.y, ref)
        if verbose:
            print(f"  fold {hold} done", flush=True)
    res = {}
    for k in kinds:
        tot = [acc[(k, g)] for g in ("train", "test") if (k, g) in acc]
        res[k] = sum(a[0] for a in tot) / sum(a[1] for a in tot)
        for g in ("train", "test"):
            if (k, g) in acc:
                res[f"{k}@{g}"] = acc[(k, g)][0] / acc[(k, g)][1]
    res["score"] = float(np.mean([res[k] for k in kinds]))
    res["score@test"] = float(np.mean([res[f"{k}@test"] for k in kinds if f"{k}@test" in res]))
    return res


def show(name, res):
    print(f"{name:10s} score {res['score']:.4f} | test-days {res['score@test']:.4f} | " +
          " ".join(f"{k} {res[k]:.3f} ({res.get(k + '@test', float('nan')):.3f})"
                   for k in ("forecast", "hidden", "hidden-future", "missing") if k in res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--variant", nargs="+", default=["v3", "v4lgb", "v4"])
    a = ap.parse_args()
    rows = get_rows(a.rebuild)
    for v in a.variant:
        t0 = time.time()
        r = run(rows, VARIANTS[v], verbose=False)
        show(v, r)
        print(f"   ({time.time() - t0:.0f}s)")
