"""Metric-aligned training: the score is raw-count MAE, so weight log-space L1 rows by count level."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import TRAIN_CAMS
from features import FC_FEATS, MS_FEATS, hidden_feats, hidden_future_feats

rows = C.get_rows()
TEST = rows["test_recs"]


def fit(X, y, w, cfg):
    return lgb.train(dict(T.PARAMS, **cfg["lgb"]), lgb.Dataset(X, y, weight=w), cfg["rounds"])


def ratio(p, y, ref):
    ok = ~np.isnan(ref) & ~np.isnan(y)
    return np.abs(p[ok] - y[ok]).sum(), np.abs(ref[ok] - y[ok]).sum()


WSCHEMES = {"none": lambda lvl: None, "level": lambda lvl: lvl + 1, "sqrt": lambda lvl: np.sqrt(lvl + 1)}
for wname, wf in WSCHEMES.items():
    acc = {k: [0, 0] for k in ("forecast", "hidden", "hidden-future", "missing")}
    for hold in TEST:
        others = [r for r in rows["recs"] if r != hold]
        trn = pd.concat([rows["fc"][r] for r in others]); te = rows["fc"][hold]
        te = te[(te.now - te.now.min()) % C.EVAL_STEP == 0]
        m = fit(trn[FC_FEATS], np.log1p(trn.y) - trn.lref, wf(trn.ref.values), T.BIG)
        a, b = ratio(np.expm1(te.lref + m.predict(te[FC_FEATS])).values, te.y.values, te.ref.values)
        acc["forecast"][0] += a; acc["forecast"][1] += b
        trn = pd.concat([rows["ms"][r] for r in others]); te = rows["ms"][hold]
        m = fit(trn[MS_FEATS], np.log1p(trn.y) - trn.lref, wf(trn.ref.values), T.SMALL)
        a, b = ratio(np.expm1(te.lref + T.MISS_SHRINK * m.predict(te[MS_FEATS])).values, te.y.values, te.ref.values)
        acc["missing"][0] += a; acc["missing"][1] += b
        for hid, tgt in C.SCEN:
            if (hold, hid, tgt) not in rows["hid"]:
                continue
            vis = [c for c in TRAIN_CAMS if c not in hid]
            htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
            hte = rows["hid"][(hold, hid, tgt)]
            best = (1e18, None, 1)
            for v in vis:
                raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
                if ok.sum() < 50: continue
                k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
                e = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
                if e < best[0]: best = (e, v, k)
            f = hidden_feats(vis)
            m = fit(htr[f], np.log1p(htr.y), wf(htr.y.values), T.SMALL)
            a, b = ratio(np.expm1(m.predict(hte[f])), hte.y.values, (best[2] * np.expm1(hte[f"{best[1]}_x"])).values)
            acc["hidden"][0] += a; acc["hidden"][1] += b
            f = hidden_future_feats(vis)
            ftr = pd.concat([rows["hf"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hf"]])
            fte = rows["hf"][(hold, hid, tgt)]; fte = fte[(fte.now - fte.now.min()) % C.EVAL_STEP == 0]
            m = fit(ftr[f], np.log1p(ftr.y), wf(ftr.y.values), T.SMALL)
            wv = hte.set_index("tod")[f"{best[1]}_x"]
            a, b = ratio(np.expm1(m.predict(fte[f])), fte.y.values, best[2] * np.expm1(wv.reindex(fte.now).values))
            acc["hidden-future"][0] += a; acc["hidden-future"][1] += b
    r = {k: round(a / b, 4) for k, (a, b) in acc.items()}
    print(f"{wname:6s}", r, "mean", round(np.mean(list(r.values())), 4), flush=True)
