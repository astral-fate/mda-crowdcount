"""Hidden-camera feature experiments on the 8-fold cv2 setup (pooled ratios, test-day folds = honest)."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import TRAIN_CAMS, load, plaza_profile, wide
from features import hidden_feats, hidden_rows

LAGS = (-20, -10, -5, 5, 10, 20)


def extend(h, vis):
    """lead/lag + plaza aggregates; h is a hidden_rows frame indexed by minute_of_day."""
    h = h.copy()
    new = []
    for v in vis:
        s = h[f"{v}_c5"]
        for L in LAGS:
            col = f"{v}_c5_s{L}"
            h[col] = s.shift(L)  # shift by L minutes (index is contiguous minutes)
            new.append(col)
    X = h[[f"{v}_c5" for v in vis]]
    for name, val in [("pl_mean", X.mean(1)), ("pl_med", X.median(1)), ("pl_n", X.notna().sum(1)),
                      ("pl_tr10", X.mean(1) - X.shift(10).mean(1)), ("pl_tr_10", X.shift(-10).mean(1) - X.mean(1))]:
        h[name] = val
        new.append(name)
    return h, new


def main():
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    prof = plaza_profile(wide(tr, rec))
    rows = {}
    for r, w in W.items():
        wd = T.weekday_of(rec, r)
        for hid, tgt in C.SCEN:
            if tgt not in w.columns or w[tgt].notna().sum() < 50:
                continue
            vis = [c for c in TRAIN_CAMS if c not in hid]
            h, new = extend(hidden_rows(w, tgt, vis, prof, wd), vis)
            rows[(r, hid, tgt)] = (h[h.y.notna()], new)
    test_recs = [r for r in W if r.startswith("202609")
                 and r in ("20260918_1100", "20260919_1100")]
    variants = {"base": lambda vis, new: hidden_feats(vis),
                "+lags": lambda vis, new: hidden_feats(vis) + [n for n in new if "_s" in n],
                "+plaza": lambda vis, new: hidden_feats(vis) + [n for n in new if n.startswith("pl_")],
                "+both": lambda vis, new: hidden_feats(vis) + new}
    for name, fsel in variants.items():
        acc = {"train": [0, 0], "test": [0, 0], "real": [0, 0]}
        for (hold, hid, tgt), (hte, new) in rows.items():
            vis = [c for c in TRAIN_CAMS if c not in hid]
            f = fsel(vis, new)
            trn = pd.concat([rows[k][0] for k in rows if k[1:] == (hid, tgt) and k[0] != hold])
            m = lgb.train(dict(T.PARAMS, **T.SMALL["lgb"]), lgb.Dataset(trn[f], np.log1p(trn.y)), T.SMALL["rounds"])
            p = np.expm1(m.predict(hte[f]))
            # reference: best scaled single visible cam (chosen on training rows)
            best = (1e18, None, 1)
            for v in vis:
                raw = np.expm1(trn[f"{v}_x"]); ok = raw.notna()
                if ok.sum() < 50: continue
                k = np.median(trn.y[ok]) / max(np.median(raw[ok]), 1e-6)
                e = np.mean(np.abs(k * raw[ok] - trn.y[ok]))
                if e < best[0]: best = (e, v, k)
            ref = best[2] * np.expm1(hte[f"{best[1]}_x"])
            ok = ref.notna()
            g = "test" if hold in test_recs else "train"
            for grp in [g] + (["real"] if g == "test" and tgt in ("cam_B", "cam_G", "cam_D") else []):
                acc[grp][0] += np.abs(p[ok] - hte.y[ok]).sum(); acc[grp][1] += np.abs(ref[ok] - hte.y[ok]).sum()
        print(f"{name:8s}", {k: round(a / b, 4) for k, (a, b) in acc.items()}, flush=True)


if __name__ == "__main__":
    main()
