"""TabPFN v2 vs our GBM ensemble for hidden-future and missing gaps (test-day folds).

  python experiments/exp_tabpfn_more.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_more_payload.pkl --out data/cache/tabpfn_more_pred.pkl
  python experiments/exp_tabpfn_more.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import train as T
import cv2 as C
from common import TRAIN_CAMS
from features import MS_FEATS, hidden_future_feats

CACHE = C.CACHE.parent
rows = C.get_rows()


def ref_cam(htr, hte, vis):
    best = (1e18, None, 1)
    for v in vis:
        if hte[f"{v}_x"].notna().mean() < 0.5:
            continue
        raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
        if ok.sum() < 50:
            continue
        k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
        e = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
        if e < best[0]:
            best = (e, v, k)
    return best[1], best[2]


def hf_cases():
    for (hold, hid, tgt), fte in rows["hf"].items():
        if hold not in rows["test_recs"]:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        others = [r for r in rows["recs"] if r != hold]
        ftr = pd.concat([rows["hf"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hf"]])
        fte = fte[(fte.now - fte.now.min()) % C.EVAL_STEP == 0]
        htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
        yield ("hf", hold, hid, tgt), vis, ftr, fte, htr, rows["hid"][(hold, hid, tgt)]


def ms_cases():
    for hold in rows["test_recs"]:
        trn = pd.concat([rows["ms"][r] for r in rows["recs"] if r != hold])
        yield ("ms", hold), trn, rows["ms"][hold]


def build():
    P = {}
    for key, vis, ftr, fte, _, _ in hf_cases():
        f = hidden_future_feats(vis)
        P[str(key)] = dict(Xtr=ftr[f].values.astype("float32"), ytr=np.log1p(ftr.y.values).astype("float32"),
                           Xte=fte[f].values.astype("float32"))
    for key, trn, te in ms_cases():
        P[str(key)] = dict(Xtr=trn[MS_FEATS].values.astype("float32"),
                           ytr=(np.log1p(trn.y) - trn.lref).values.astype("float32"),
                           Xte=te[MS_FEATS].values.astype("float32"))
    pickle.dump(P, open(CACHE / "tabpfn_more_payload.pkl", "wb"))
    print(len(P), "cases")


def ens(X, y, Xt, w=None):
    lgbs = [lgb.train(dict(T.PARAMS, **T.SMALL["lgb"], seed=s, bagging_seed=s, feature_fraction_seed=s),
                      lgb.Dataset(X, y, weight=w), T.SMALL["rounds"]) for s in T.SEEDS]
    cat = CatBoostRegressor(loss_function="MAE", iterations=T.SMALL["cat_iter"], learning_rate=0.05,
                            depth=T.SMALL["cat_depth"], verbose=0, random_seed=0).fit(X, y, sample_weight=w)
    return T.Ensemble(lgbs, cat).predict(Xt)


def evaluate():
    pred = pickle.load(open(CACHE / "tabpfn_more_pred.pkl", "rb"))
    acc = {}

    def add(grp, cands, y, ref):
        ok = ~np.isnan(ref) & ~np.isnan(y)
        for n, p in cands.items():
            a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
            a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()

    for key, vis, ftr, fte, htr, hte in hf_cases():
        f = hidden_future_feats(vis)
        g = np.expm1(ens(ftr[f], np.log1p(ftr.y), fte[f], np.sqrt(ftr.y + 1)))
        tp = np.expm1(pred[str(key)])
        rc, rk = ref_cam(htr, hte, vis)
        ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values)
        cands = {"gbm": g, "tabpfn": tp, "50/50": .5 * g + .5 * tp, "70tab": .3 * g + .7 * tp}
        add("hidden-future all", cands, fte.y.values, ref)
        if key[3] in ("cam_B", "cam_G", "cam_D"):
            add("hidden-future B/G/D", cands, fte.y.values, ref)
    for key, trn, te in ms_cases():
        lg = ens(trn[MS_FEATS], np.log1p(trn.y) - trn.lref, te[MS_FEATS], np.sqrt(trn.ref + 1))
        lt = pred[str(key)]
        cands = {f"gbm s{s}": np.expm1(te.lref + s * lg) for s in (0.5, 1.0)}
        cands.update({f"tabpfn s{s}": np.expm1(te.lref + s * lt) for s in (0.5, 1.0)})
        cands["50/50 s1"] = np.expm1(te.lref + 0.5 * lg + 0.5 * lt)
        add("missing (dense gaps)", cands, te.y.values, te.ref.values)
    for grp, d in acc.items():
        print(f"{grp:22s}", {n: round(a / b, 4) for n, (a, b) in d.items()})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
