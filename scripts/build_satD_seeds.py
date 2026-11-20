"""Saturday camera D hidden-future with MORE SEEDS (G61 passed: 10 LightGBM + 3 CatBoost beat a typical 3+1 draw by
-0.0036 on the mean of 4 rehearsals, 3/4 better). Exact production recipe = models/v10 (data/preds/v10/gbm.csv =
data/preds/v27ms/gbm.csv on these rows): hidden-future ensemble (SMALL, sqrt(y+1) weights) blended 0.7 / 0.3 with the
hidden_simple mapping applied to the BIG forecast ensemble's visible-camera forecasts (via_forecast 0.3). Both seed-noisy
ensembles get LightGBM seeds 0-9 + CatBoost seeds 0-2 (saved seeds 0-2 / CatBoost 0 reused); the forecast ensemble is
kept as saved.
Controls: (1) the saved models reproduce the production rows; (2) LightGBM seed 0 retrained here reproduces the saved
seed-0 model on the test rows (same training set).
  python scripts/build_satD_seeds.py fit                -> data/cache/satD_hf_s10.csv (id, old, new)
  python scripts/build_satD_seeds.py apply <in> <out>   -> submissions/<out>.csv = <in> with Saturday D hf = new
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / p))
SAT, TGT, CACHE = "20260919_1100", "cam_D", ROOT / "data" / "cache" / "satD_hf_s10.csv"
NL, NC = 10, 3


def fit():
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    import features as F
    import pipeline as P
    import train as T
    from common import TRAIN_CAMS, load, wide
    cfg = yaml.safe_load(open(ROOT / "configs" / "v10.yaml", encoding="utf-8"))
    st = T.Store("v10", infer_only=True)
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    W_all = {**W_tr, **W_te}
    P.set_gap_lengths(cfg, te)
    prof = pd.read_csv(st.dir / "profile.csv", index_col=0).iloc[:, 0]
    holes = te[te.id.notna()]
    W, wd = W_te[SAT], T.weekday_of(rec, SAT)
    H = holes[holes.recording == SAT]
    recs = list(W_tr) + [o for o in W_te if o != SAT]
    vis = [c for c in TRAIN_CAMS if c not in T.HIDDEN[SAT]]
    chf, small = cfg["gbm"]["hidden_future"], P.SIZES["SMALL"]
    assert chf["via_forecast"] == 0.3 and chf["weight"] == "sqrt" and chf["size"] == "SMALL"
    hf_f = F.hidden_future_feats(vis)
    hs_f = [f"{v}_x" for v in vis] + ["tod", "sat"] + F.PR_COLS
    mf = st.ens(f"forecast_{SAT}", None, F.FC_FEATS, P.SIZES["BIG"])
    mhf = st.ens(f"hidden_future_{TGT}_{SAT}", None, hf_f, small)
    mhs = st.ens(f"hidden_simple_{TGT}_{SAT}", None, hs_f, small)

    # test rows per origin (as stage_gbm): hidden-future features and the forecast-mapped features
    G = H[(H.kind == "hidden-future") & (H.unit == TGT)]
    blocks = []
    for now, gg in G.groupby("now_minute_of_day"):
        Wn = W.copy()
        Wn.loc[Wn.index > now, :] = np.nan
        d = F.hidden_future_rows(Wn, TGT, vis, [int(now)], prof, wd, with_target=False)
        fc = F.forecast_rows(Wn, [int(now)], [v for v in vis if v in Wn.columns], prof, wd, with_target=False)
        fc["lp"] = fc.lref + mf.predict(fc[F.FC_FEATS])
        FP = fc.pivot_table(index="h", columns="cam", values="lp")
        X = pd.DataFrame({f"{v}_x": FP[v].reindex(d.h).values if v in FP.columns else np.nan for v in vis})
        X["tod"] = (d.now + d.h).values
        X["sat"] = int(F._wd(wd) == "Sat")
        X = F.add_prayer(X, wd, "tod")
        blocks.append((gg, d.reset_index(drop=True), X))

    def rows(pred_hf, pred_hs):
        out = {}
        for (gg, d, X), a, b in zip(blocks, pred_hf, pred_hs):
            look = dict(zip((d.now + d.h).astype(int), 0.7 * np.expm1(a) + 0.3 * np.expm1(b)))
            out.update({x.id: look.get(int(x.minute_of_day), np.nan) for x in gg.itertuples()})
        return pd.Series(out)

    old = rows([mhf.predict(d[hf_f]) for _, d, _ in blocks], [mhs.predict(X[hs_f]) for _, _, X in blocks])
    prod = pd.read_csv(ROOT / "data" / "preds" / "v10" / "gbm.csv").set_index("id").gbm.reindex(old.index)
    e = (old - prod).abs().max()
    print(f"control 1: saved models vs production rows, max |diff| {e:.2e} on {len(old)} rows")
    assert e < 1e-6

    dh = P.hf_train_rows(cfg, W_all, rec, prof, recs, TGT, vis)
    Xh, yh, wh = dh[hf_f], np.log1p(dh.y), P.weight_fn("sqrt")(dh.y)
    ds = P.hidden_train_rows(cfg, W_all, rec, prof, recs, TGT, vis)
    Xs, ys = ds[hs_f], np.log1p(ds.y)
    prm = lambda sd: dict(T.PARAMS, **small["lgb"], seed=sd, bagging_seed=sd, feature_fraction_seed=sd)  # noqa: E731
    Dt = pd.concat([d[hf_f] for _, d, _ in blocks])
    m0 = lgb.train(prm(0), lgb.Dataset(Xh, yh, weight=wh), small["rounds"])
    e0 = np.abs(m0.predict(Dt) - mhf.lgbs[0].predict(Dt)).max()
    print(f"control 2: LightGBM seed 0 retrained vs saved, max |diff| (log scale) {e0:.2e} ({len(Xh)} training rows)")
    assert e0 < 1e-6

    def grow(ens, X, y, w):
        L = list(ens.lgbs) + [lgb.train(prm(sd), lgb.Dataset(X, y, weight=w), small["rounds"]) for sd in range(3, NL)]
        C = [ens.cat] + [CatBoostRegressor(loss_function="MAE", iterations=small["cat_iter"], learning_rate=0.05,
                                           depth=small["cat_depth"], verbose=0, random_seed=sd).fit(X, y, sample_weight=w)
                         for sd in range(1, NC)]
        return lambda Z: 0.5 * np.mean([m.predict(Z) for m in L], 0) + 0.5 * np.mean([c.predict(Z) for c in C], 0)
    phf, phs = grow(mhf, Xh, yh, wh), grow(mhs, Xs, ys, None)
    new = rows([phf(d[hf_f]) for _, d, _ in blocks], [phs(X[hs_f]) for _, _, X in blocks])
    pd.DataFrame({"old": old, "new": new.reindex(old.index)}).rename_axis("id").reset_index().to_csv(CACHE, index=False)
    r = (new.reindex(old.index) / old)
    print(f"wrote {CACHE}: mean old {old.mean():.1f} new {new.mean():.1f}; mean |shift| {(new - old).abs().mean():.2f} people; "
          f"ratio new/old p5 {r.quantile(.05):.3f} median {r.median():.3f} p95 {r.quantile(.95):.3f}")


def apply(src, name):
    from build_v60 import SUB, write
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    p = pd.read_csv(SUB / f"{src}.csv").set_index("id").people.reindex(h.index)
    c = pd.read_csv(CACHE).set_index("id")
    m = (h.recording == SAT) & (h.kind == "hidden-future") & (h.unit == TGT)
    assert set(c.index) == set(h.index[m])
    assert (p[m] - c.old.reindex(h.index[m])).abs().max() < 2e-3, f"{src}: Saturday D hf rows are not the production GBM rows"
    q = p.copy()
    q[m] = c.new.reindex(h.index[m]).values
    write(name, q, src, f"{name}: {src} with SATURDAY camera D hidden-future = production GBM recipe with 10 LightGBM + "
          "3 CatBoost seeds (G61). Friday identical, so public reads exactly like the source.", h, p, src,
          built_by="scripts/build_satD_seeds.py")


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else apply(sys.argv[2], sys.argv[3])
