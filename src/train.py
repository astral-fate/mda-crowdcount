"""Train LightGBM models for the four hole kinds, CV on train days, write submission.

usage: python src/train.py [--cv] [--no-sub]
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import lightgbm as lgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import ROOT, SUB, TRAIN_CAMS, load, plaza_profile, wide  # noqa: E402
import features as F  # noqa: E402
import lowrank  # noqa: E402
from features import (FC_FEATS, MS_FEATS, forecast_rows, hidden_feats,  # noqa: E402
                      hidden_future_feats, hidden_future_rows, hidden_rows, missing_rows)

RNG = np.random.default_rng(0)
GAP_LENGTHS = None  # optional list of gap lengths to draw simulated gaps from (default uniform 5-20)
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=0)
HIDDEN = {"20260918_1100": ["cam_B", "cam_G"], "20260919_1100": ["cam_D"]}
# replica tests (scripts/make_replica.py): full train days masked with the real test layout of the same weekday
HIDDEN.update({"20260911_1100": ["cam_B", "cam_G"], "20260912_1100": ["cam_D"]})
# validation bank v2 (scripts/replica_layouts.py): a replica run names its own hidden cameras, "rec=cam_D,cam_G"
if os.environ.get("MDA_HIDDEN"):
    _r, _c = os.environ["MDA_HIDDEN"].split("=")
    HIDDEN[_r] = _c.split(",")
FULL_TRAIN = ["20260911_1100", "20260912_1100"]


def fit(X, y, rounds):
    return lgb.train(PARAMS, lgb.Dataset(X, y), num_boost_round=rounds)


# per-kind ensembles (tuned on cached CV folds, see src/exp_models.py): 3 LightGBM seeds + CatBoost, 50/50
BIG = dict(lgb=dict(num_leaves=63, min_data_in_leaf=100, learning_rate=0.03), rounds=600, cat_depth=6, cat_iter=1200)
SMALL = dict(lgb=dict(num_leaves=7, min_data_in_leaf=20, learning_rate=0.05), rounds=300, cat_depth=4, cat_iter=600)
SEEDS = (0, 1, 2)
MISS_ROUNDS = 6
# missing-gap correction is shrunk halfway toward linear interpolation: on the test-day folds of
# src/cv2.py the full correction does not beat interpolation (1.012) while the half one does (0.978)
MISS_SHRINK = 0.5


class Ensemble:
    def __init__(self, lgbs, cat, w=0.5):
        self.lgbs, self.cat, self.w = lgbs, cat, w

    def predict(self, X):
        pl = np.mean([m.predict(X) for m in self.lgbs], 0)
        return self.w * pl + (1 - self.w) * self.cat.predict(X)


class Store:
    """Persists every model of a run under models/<name>/ so inference never needs retraining.
    get(key, make_xy, rounds, feats): load models/<name>/<key>.txt if present (and not --retrain),
    else build (X, y), train, save booster + feature list + train log."""

    def __init__(self, name, retrain=False, infer_only=False):
        self.dir = ROOT / "models" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.retrain, self.infer_only = retrain, infer_only
        self.meta_path = self.dir / "meta.json"
        self.meta = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {"models": {}}

    def get(self, key, make_xy, rounds, feats):
        f = self.dir / f"{key}.txt"
        if f.exists() and not self.retrain:
            return lgb.Booster(model_file=str(f))
        if self.infer_only:
            raise FileNotFoundError(f"{f} missing; run training first")
        X, y = make_xy()
        t = time.time()
        m = fit(X[feats], y, rounds)
        m.save_model(str(f))
        self.meta["models"][key] = dict(file=f.name, rounds=rounds, n_train=int(len(X)), feats=feats,
                                        train_mae=float(np.mean(np.abs(m.predict(X[feats]) - y))),
                                        secs=round(time.time() - t, 1))
        self.save_meta()
        print(f"  trained+saved {key} ({len(X)} rows)", flush=True)
        return m

    def ens(self, key, make_xy, feats, cfg):
        """3-seed LightGBM + CatBoost; each member saved as models/<name>/<key>__lgb<seed>.txt / __cat.cbm."""
        files = [self.dir / f"{key}__lgb{s}.txt" for s in SEEDS] + [self.dir / f"{key}__cat.cbm"]
        if all(f.exists() for f in files) and not self.retrain:
            cat = CatBoostRegressor()
            cat.load_model(str(files[-1]))
            return Ensemble([lgb.Booster(model_file=str(f)) for f in files[:-1]], cat)
        if self.infer_only:
            raise FileNotFoundError(f"{key} ensemble incomplete in {self.dir}; run training first")
        res = make_xy()  # (X, y) or (X, y, sample_weight)
        X, y = res[0], res[1]
        w = None if len(res) < 3 or res[2] is None else np.asarray(res[2], float)
        X = X[feats]
        t = time.time()
        lgbs = []
        for sd, f in zip(SEEDS, files):
            prm = dict(PARAMS, **cfg["lgb"], seed=sd, bagging_seed=sd, feature_fraction_seed=sd)
            m = lgb.train(prm, lgb.Dataset(X, y, weight=w), cfg["rounds"])
            m.save_model(str(f))
            lgbs.append(m)
        cat = CatBoostRegressor(loss_function="MAE", iterations=cfg["cat_iter"], learning_rate=0.05,
                                depth=cfg["cat_depth"], verbose=0, random_seed=0)
        cat.fit(X, y, sample_weight=w)
        cat.save_model(str(files[-1]))
        e = Ensemble(lgbs, cat)
        self.meta["models"][key] = dict(files=[f.name for f in files], cfg=cfg, n_train=int(len(X)), feats=feats,
                                        train_mae=float(np.mean(np.abs(e.predict(X) - y))),
                                        secs=round(time.time() - t, 1))
        self.save_meta()
        print(f"  trained+saved {key} ({len(X)} rows, {round(time.time() - t)}s)", flush=True)
        return e

    def save_meta(self, **extra):
        self.meta.update(extra)
        self.meta["params"] = PARAMS
        self.meta_path.write_text(json.dumps(self.meta, indent=2, default=str))


def weekday_of(rec, r):
    """returns the recording id; features.py resolves day/weekday (and prayer times) via DAYINFO."""
    if r not in F.DAYINFO:
        row = rec.loc[rec.recording == r].iloc[0]
        F.DAYINFO[r] = (row["day"], row["weekday"])
    return r


# ------------------------------------------------------------------ builders
def build_forecast(W_by, rec, prof, recs, step=1):
    out = []
    for r in recs:
        W = W_by[r]
        nows = W.index.values[15::step]
        out.append(forecast_rows(W, nows, [c for c in W.columns], prof, weekday_of(rec, r)).assign(rec=r))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ test-shaped (masked) training rows
# The real test blanks EVERY camera for 30 min after each forecast `now` (nows ~50-60 min apart). Fully observed
# training days never look like that, so rows built on them see histories / lead-lag windows the test never has.
# These builders re-mask dense days with random test-like schedules before building rows.
def is_dense(W):
    allna = W.isna().all(axis=1).values
    run = best = 0
    for v in allna:
        run = run + 1 if v else 0
        best = max(best, run)
    return best < 20


def blank_schedules(W, K, seed):
    rng = np.random.default_rng(seed)
    mins = W.index.values
    out = []
    for _ in range(K):
        t, nows = int(mins[0]) + int(rng.integers(20, 29)), []
        while t + 15 <= mins[-1]:
            nows.append(t)
            t += int(rng.integers(50, 61))
        out.append(nows)
    return out


def apply_blanks(W, nows, before=None):
    """blank every camera for 30 min after each now (only nows < `before` when given)."""
    Wm = W.copy()
    for n in nows:
        if before is None or n < before:
            Wm.loc[n + 1:n + 30, :] = np.nan
    return Wm


def _dense_recs(W_by, recs):
    return [r for r in recs if is_dense(W_by[r]) and len(W_by[r]) >= 120]


def build_forecast_masked(W_by, rec, prof, recs, K, seed=0):
    """rows only at schedule nows (right before a blank), history masked by the earlier blanks: test-shaped."""
    out = []
    for j, r in enumerate(_dense_recs(W_by, recs)):
        W = W_by[r]
        for k, nows in enumerate(blank_schedules(W, K, seed + 1000 * j)):
            for t in nows:
                d = forecast_rows(apply_blanks(W, nows, before=t), [t], list(W.columns), prof, weekday_of(rec, r))
                out.append(d.assign(rec=r, sched=k))
    return pd.concat(out, ignore_index=True)


def build_hidden_masked(W_by, rec, prof, recs, target, visible, K, seed=0):
    out = []
    for j, r in enumerate(_dense_recs(W_by, recs)):
        W = W_by[r]
        if target not in W.columns:
            continue
        for k, nows in enumerate(blank_schedules(W, K, seed + 1000 * j)):
            d = hidden_rows(apply_blanks(W, nows), target, visible, prof, weekday_of(rec, r)).assign(rec=r, sched=k)
            out.append(d[d.y.notna()])
    return pd.concat(out)


def build_hf_masked(W_by, rec, prof, recs, target, visible, K, seed=0):
    out = []
    for j, r in enumerate(_dense_recs(W_by, recs)):
        W = W_by[r]
        if target not in W.columns:
            continue
        for k, nows in enumerate(blank_schedules(W, K, seed + 1000 * j)):
            for t in nows:
                out.append(hidden_future_rows(apply_blanks(W, nows, before=t), target, visible, [t], prof,
                                              weekday_of(rec, r)).assign(rec=r, sched=k))
    return pd.concat(out, ignore_index=True)


def with_masked(base, masked, mode, W_by, recs):
    """mode add: base + masked rows; replace: dense days' base rows swapped for their masked rows."""
    if mode == "replace":
        dense = set(_dense_recs(W_by, recs))
        base = base[~base.rec.isin(dense)]
    return pd.concat([base, masked], ignore_index=True)


def build_hidden(W_by, rec, prof, recs, target, visible):
    out = [hidden_rows(W_by[r], target, visible, prof, weekday_of(rec, r)).assign(rec=r)
           for r in recs if target in W_by[r].columns]
    d = pd.concat(out)
    return d[d.y.notna()]


def build_hf(W_by, rec, prof, recs, target, visible, step=2):
    out = []
    for r in recs:
        W = W_by[r]
        if target not in W.columns:
            continue
        out.append(hidden_future_rows(W, target, visible, W.index.values[10::step], prof,
                                      weekday_of(rec, r)).assign(rec=r))
    return pd.concat(out, ignore_index=True)


def simulate_gaps(W, n):
    gaps = []
    cams = list(W.columns)
    mins = W.index.values
    for _ in range(n * 5):
        if len(gaps) >= n:
            break
        c = cams[RNG.integers(len(cams))]
        L = int(RNG.choice(GAP_LENGTHS)) if GAP_LENGTHS else int(RNG.integers(5, 21))
        i = int(RNG.integers(3, len(mins) - L - 3))
        a = W[c].values
        if np.isnan(a[i - 1]) or np.isnan(a[i + L]) or np.isnan(a[i:i + L]).all():
            continue
        if any(g[0] == c and abs(g[1] - mins[i]) < 40 for g in gaps):
            continue
        gaps.append((c, mins[i], mins[i + L - 1]))
    return gaps


def build_missing(W_by, rec, prof, recs, per_rec=300):
    out = []
    for r in recs:
        W = W_by[r]
        gaps = simulate_gaps(W, per_rec)
        Wb = W.copy()
        for c, s, e in gaps:
            Wb.loc[s:e, c] = np.nan
        d = missing_rows(Wb, gaps, prof, weekday_of(rec, r), truth=W, LR=lowrank.complete(Wb)).assign(rec=r)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    return d[d.y.notna() & d.ref.notna()]


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


# ------------------------------------------------------------------ CV
def cv(W_by, rec):
    recs = list(W_by)
    ratios = {k: [] for k in ["forecast", "hidden", "hidden-future", "missing"]}
    for hold in FULL_TRAIN:
        trn = [r for r in recs if r != hold]
        prof = plaza_profile({r: W_by[r] for r in trn})
        wd = weekday_of(rec, hold)
        Wh = W_by[hold]
        # forecast: test-like nows
        ftr = build_forecast(W_by, rec, prof, trn)
        nows = np.arange(682, 1230, 55)
        fte = forecast_rows(Wh, nows, list(Wh.columns), prof, wd)
        m = fit(ftr[FC_FEATS], np.log1p(ftr.y) - ftr.lref, 600)
        p = np.expm1(fte.lref + m.predict(fte[FC_FEATS]))
        ratios["forecast"].append(mae(p, fte.y) / mae(fte.ref, fte.y))
        # hidden + hidden-future for each test hidden scenario
        for hid in (["cam_B", "cam_G"], ["cam_D"]):
            vis = [c for c in TRAIN_CAMS if c not in hid]
            for tgt in hid:
                # reference: best single visible camera, scaled (on training days)
                htr = build_hidden(W_by, rec, prof, trn, tgt, vis)
                hte = build_hidden({hold: Wh}, rec, prof, [hold], tgt, vis)
                ref_cam, ref_k, best = None, None, 1e18
                for v in vis:
                    raw = np.expm1(htr[f"{v}_x"])
                    ok = raw.notna()
                    k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
                    e = mae(k * raw[ok], htr.y[ok])
                    if e < best:
                        best, ref_cam, ref_k = e, v, k
                href = ref_k * np.expm1(hte[f"{ref_cam}_x"])
                ok = href.notna()
                mh = fit(htr[hidden_feats(vis)], np.log1p(htr.y), 500)
                ph = np.expm1(mh.predict(hte[hidden_feats(vis)]))
                ratios["hidden"].append(mae(ph[ok], hte.y[ok]) / mae(href[ok], hte.y[ok]))
                # hidden-future
                hftr = build_hf(W_by, rec, prof, trn, tgt, vis)
                hfte = hidden_future_rows(Wh, tgt, vis, nows, prof, wd)
                mhf = fit(hftr[hidden_future_feats(vis)], np.log1p(hftr.y), 500)
                phf = np.expm1(mhf.predict(hfte[hidden_future_feats(vis)]))
                rv = np.array([ref_k * Wh[ref_cam].get(t, np.nan) for t in hfte.now])
                ok = ~np.isnan(rv)
                ratios["hidden-future"].append(mae(phf[ok], hfte.y[ok]) / mae(rv[ok], hfte.y[ok]))
        # missing
        mtr = build_missing(W_by, rec, prof, trn)
        mte = build_missing({hold: Wh}, rec, prof, [hold], per_rec=60)
        mm = fit(mtr[MS_FEATS], np.log1p(mtr.y) - mtr.lref, 400)
        pm = np.expm1(mte.lref + mm.predict(mte[MS_FEATS]))
        ratios["missing"].append(mae(pm, mte.y) / mae(mte.ref, mte.y))
        print(hold, {k: np.round(v[-1], 3) for k, v in ratios.items()}, flush=True)
    summ = {k: float(np.mean(v)) for k, v in ratios.items()}
    score = float(np.mean(list(summ.values())))
    print("CV ratios:", {k: round(v, 3) for k, v in summ.items()}, "score:", round(score, 4))
    return dict(ratios=summ, score=score, folds={k: [float(x) for x in v] for k, v in ratios.items()})


# ------------------------------------------------------------------ predict test
def predict(W_tr, W_te, rec, te, st):
    pf = st.dir / "profile.csv"
    if pf.exists() and not st.retrain:
        prof = pd.read_csv(pf, index_col=0).iloc[:, 0]
    else:
        if st.infer_only:
            raise FileNotFoundError(pf)
        prof = plaza_profile(W_tr)
        prof.rename("profile").to_csv(pf)
    holes = te[te.id.notna()].copy()
    preds = {}

    # Every model for test recording r trains on the training days plus the OTHER test recording's
    # released rows ("models may be trained on any released row"); never on r itself.
    W_all = {**W_tr, **W_te}

    for r, W in W_te.items():
        wd = weekday_of(rec, r)
        H = holes[holes.recording == r]
        recs = list(W_tr) + [o for o in W_te if o != r]

        def xy_fc():
            d = build_forecast(W_all, rec, prof, recs)
            return d, np.log1p(d.y) - d.lref

        def xy_ms():
            parts = []
            for k in range(MISS_ROUNDS):
                globals()["RNG"] = np.random.default_rng(100 + k)
                parts.append(build_missing(W_all, rec, prof, recs))
            d = pd.concat(parts, ignore_index=True)
            return d, np.log1p(d.y) - d.lref

        mf = st.ens(f"forecast_{r}", xy_fc, FC_FEATS, BIG)
        mm = st.ens(f"missing_{r}", xy_ms, MS_FEATS, SMALL)
        # forecast -- for each now, mask everything after now
        F = H[H.kind == "forecast"]
        for now, g in F.groupby("now_minute_of_day"):
            Wn = W.copy()
            Wn.loc[Wn.index > now, :] = np.nan
            d = forecast_rows(Wn, [int(now)], list(g.unit.unique()), prof, wd, with_target=False)
            d["pred"] = np.expm1(d.lref + mf.predict(d[FC_FEATS]))
            look = {(row.cam, int(row.now + row.h)): row.pred for row in d.itertuples()}
            for row in g.itertuples():
                preds[row.id] = look.get((row.unit, int(row.minute_of_day)), np.nan)
        # hidden + hidden-future
        hid = HIDDEN[r]
        vis = [c for c in TRAIN_CAMS if c not in hid]
        for tgt in hid:
            mh = st.ens(f"hidden_{tgt}_{r}", lambda: (lambda d: (d, np.log1p(d.y)))(
                build_hidden(W_all, rec, prof, recs, tgt, vis)), hidden_feats(vis), SMALL)
            hte = hidden_rows(W, tgt, vis, prof, wd, with_target=False)
            ph = pd.Series(np.expm1(mh.predict(hte[hidden_feats(vis)])), index=hte.index)
            for row in H[(H.kind == "hidden") & (H.unit == tgt)].itertuples():
                preds[row.id] = ph.get(row.minute_of_day, np.nan)
            mhf = st.ens(f"hidden_future_{tgt}_{r}", lambda: (lambda d: (d, np.log1p(d.y)))(
                build_hf(W_all, rec, prof, recs, tgt, vis)), hidden_future_feats(vis), SMALL)
            G = H[(H.kind == "hidden-future") & (H.unit == tgt)]
            for now, g in G.groupby("now_minute_of_day"):
                Wn = W.copy()
                Wn.loc[Wn.index > now, :] = np.nan
                d = hidden_future_rows(Wn, tgt, vis, [int(now)], prof, wd, with_target=False)
                d["pred"] = np.expm1(mhf.predict(d[hidden_future_feats(vis)]))
                look = dict(zip((d.now + d.h).astype(int), d.pred))
                for row in g.itertuples():
                    preds[row.id] = look.get(int(row.minute_of_day), np.nan)
        # missing: contiguous runs per cam
        M = H[H.kind == "missing"].sort_values(["unit", "minute_of_day"])
        gaps = []
        for c, g in M.groupby("unit"):
            m = g.minute_of_day.values
            starts = np.r_[0, np.where(np.diff(m) > 1)[0] + 1]
            ends = np.r_[starts[1:] - 1, len(m) - 1]
            gaps += [(c, int(m[s]), int(m[e])) for s, e in zip(starts, ends)]
        d = missing_rows(W, gaps, prof, wd, LR=lowrank.complete(W))
        d["pred"] = np.expm1(d.lref + MISS_SHRINK * mm.predict(d[MS_FEATS]))
        look = {(row.cam, int(row.minute_of_day)): row.pred for row in d.itertuples()}
        for row in M.itertuples():
            preds[row.id] = look.get((row.unit, int(row.minute_of_day)), np.nan)

    sub = pd.read_csv(__import__("common").RAW / "sample_submission.csv")
    base = dict(zip(sub.id, sub.people))
    p = sub.id.map(preds)
    nmiss = int(p.isna().sum())
    sub["people"] = p.fillna(sub.id.map(base)).clip(lower=0).round(3)
    print("holes filled from baseline:", nmiss)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--no-sub", action="store_true")
    ap.add_argument("--name", default="ens_v4")
    ap.add_argument("--retrain", action="store_true", help="ignore saved models and retrain")
    ap.add_argument("--infer", action="store_true", help="load saved models only, never train")
    a = ap.parse_args()
    st = Store(a.name, retrain=a.retrain, infer_only=a.infer)
    tr, te, rec = load()
    W_tr = wide(tr, rec)
    W_te = wide(te[te.id.isna()], rec)
    if a.cv:
        st.save_meta(cv=cv(W_tr, rec))
    if not a.no_sub:
        sub = predict(W_tr, W_te, rec, te, st)
        sub.to_csv(st.dir / "submission.csv", index=False)
        SUB.mkdir(exist_ok=True)
        path = SUB / f"{a.name}.csv"
        sub.to_csv(path, index=False)
        print("wrote", path, sub.shape)


if __name__ == "__main__":
    main()
