"""TabPFN vs our GBM ensemble for the hidden camera, on the test-day folds (every hidden scenario).

  python experiments/exp_tabpfn_hidden.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_hidden_payload.pkl --out data/cache/tabpfn_hidden_pred.pkl
  python experiments/exp_tabpfn_hidden.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import TRAIN_CAMS
from features import hidden_feats

CACHE = C.CACHE.parent


def cases():
    rows = C.get_rows()
    for (hold, hid, tgt), hte in rows["hid"].items():
        if hold not in rows["test_recs"]:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        others = [r for r in rows["recs"] if r != hold]
        htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
        yield (hold, hid, tgt), vis, htr, hte


def build():
    P = {}
    for key, vis, htr, hte in cases():
        f = hidden_feats(vis)
        P[str(key)] = dict(Xtr=htr[f].values.astype("float32"), ytr=np.log1p(htr.y.values).astype("float32"),
                           Xte=hte[f].values.astype("float32"))
    pickle.dump(P, open(CACHE / "tabpfn_hidden_payload.pkl", "wb"))
    print(len(P), "cases")


def evaluate():
    pred = pickle.load(open(CACHE / "tabpfn_hidden_pred.pkl", "rb"))
    acc = {}
    for key, vis, htr, hte in cases():
        f = hidden_feats(vis)
        import lightgbm as lgb
        from catboost import CatBoostRegressor
        lgbs = [lgb.train(dict(T.PARAMS, **T.SMALL["lgb"], seed=s, bagging_seed=s, feature_fraction_seed=s),
                          lgb.Dataset(htr[f], np.log1p(htr.y)), T.SMALL["rounds"]) for s in T.SEEDS]
        cat = CatBoostRegressor(loss_function="MAE", iterations=T.SMALL["cat_iter"], learning_rate=0.05,
                                depth=T.SMALL["cat_depth"], verbose=0, random_seed=0).fit(htr[f], np.log1p(htr.y))
        g = np.expm1(T.Ensemble(lgbs, cat).predict(hte[f]))
        tp = np.expm1(pred[str(key)])
        best = (1e18, None, 1)
        for v in vis:
            if hte[f"{v}_x"].notna().mean() < 0.5: continue  # reference must be visible on the held-out day
            raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
            if ok.sum() < 50: continue
            k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
            er = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
            if er < best[0]: best = (er, v, k)
        ref = (best[2] * np.expm1(hte[f"{best[1]}_x"])).values
        y = hte.y.values
        ok = ~np.isnan(ref)
        cands = {"gbm_ens": g, "tabpfn": tp}
        for w in (0.3, 0.5, 0.7):
            cands[f"gbm+{w}tabpfn"] = (1 - w) * g + w * tp
        real = key[2] in ("cam_B", "cam_G", "cam_D")
        for n, p in cands.items():
            for grp in ["all"] + (["real B/G/D"] if real else []) + [f"fold {key[0][:8]}"]:
                a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    for grp, d in acc.items():
        print(f"{grp:12s}", {n: round(a / b, 4) for n, (a, b) in d.items()})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
