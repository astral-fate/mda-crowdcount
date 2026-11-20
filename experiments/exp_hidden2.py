"""Hidden-camera: camera-agnostic plaza-state features (PCA / shares / ranks), Traffic4cast-style.
Pooled ratios over the 8-fold cv2 setup; test-day folds are the honest proxy."""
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
from features import hidden_feats

TEST = ("20260918_1100", "20260919_1100")


def add_state(trn, te, vis, k=3):
    """PCA on visible cams' log c5 (fit on training rows, NaN -> column mean), shares and ranks."""
    cols = [f"{v}_c5" for v in vis]
    mu = trn[cols].mean()
    Xtr = (trn[cols].fillna(mu) - mu).values
    _, _, Vt = np.linalg.svd(Xtr, full_matrices=False)
    out = []
    for d in (trn, te):
        d = d.copy()
        X = (d[cols].fillna(mu) - mu).values
        Z = X @ Vt[:k].T
        for i in range(k):
            d[f"pca{i}"] = Z[:, i]
        for c in cols:
            d[f"{c}_share"] = d[c] - d["pl_mean"]
            d[f"{c}_rank"] = d[cols].rank(axis=1, pct=True)[c]
        out.append(d)
    new = [f"pca{i}" for i in range(k)] + [f"{c}_share" for c in cols] + [f"{c}_rank" for c in cols]
    return out[0], out[1], new


def run(rows, sel):
    acc = {"train": [0, 0], "test": [0, 0], "real": [0, 0]}
    for (hold, hid, tgt), hte in rows["hid"].items():
        vis = [c for c in TRAIN_CAMS if c not in hid]
        trn = pd.concat([rows["hid"][k] for k in rows["hid"] if k[1:] == (hid, tgt) and k[0] != hold])
        trn2, te2, new = add_state(trn, hte, vis)
        f = hidden_feats(vis) + sel(new)
        m = lgb.train(dict(T.PARAMS, **T.SMALL["lgb"]), lgb.Dataset(trn2[f], np.log1p(trn2.y)), T.SMALL["rounds"])
        p = np.expm1(m.predict(te2[f]))
        best = (1e18, None, 1)
        for v in vis:
            raw = np.expm1(trn[f"{v}_x"]); ok = raw.notna()
            if ok.sum() < 50: continue
            kk = np.median(trn.y[ok]) / max(np.median(raw[ok]), 1e-6)
            e = np.mean(np.abs(kk * raw[ok] - trn.y[ok]))
            if e < best[0]: best = (e, v, kk)
        ref = best[2] * np.expm1(hte[f"{best[1]}_x"]); ok = ref.notna()
        g = "test" if hold in TEST else "train"
        for grp in [g] + (["real"] if g == "test" and tgt in ("cam_B", "cam_G", "cam_D") else []):
            acc[grp][0] += np.abs(p[ok] - hte.y[ok]).sum(); acc[grp][1] += np.abs(ref[ok] - hte.y[ok]).sum()
    return {k: round(a / b, 4) for k, (a, b) in acc.items()}


if __name__ == "__main__":
    rows = C.get_rows()
    for name, sel in {"current": lambda n: [], "+pca": lambda n: [x for x in n if x.startswith("pca")],
                      "+shares": lambda n: [x for x in n if x.endswith("_share")],
                      "+ranks": lambda n: [x for x in n if x.endswith("_rank")], "+all": lambda n: n}.items():
        print(f"{name:8s}", run(rows, sel), flush=True)
