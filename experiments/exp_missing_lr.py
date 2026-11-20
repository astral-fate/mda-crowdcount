"""Missing gaps: does low-rank completion help? 8-fold cv2, test-day folds = honest proxy."""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import load, plaza_profile, wide
from features import MS_FEATS

rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))
ms = {}
for r, w in W.items():
    parts = []
    for k in range(T.MISS_ROUNDS):
        T.RNG = np.random.default_rng(100 + k)
        parts.append(T.build_missing({r: w}, rec, prof, [r]))
    ms[r] = pd.concat(parts, ignore_index=True)
    print("  built", r, len(ms[r]), flush=True)
rows["ms"] = ms
with open(C.CACHE, "wb") as fh:
    pickle.dump(rows, fh)

base = [f for f in MS_FEATS if not f.startswith("lr_")]
for name, feats, shrink in [("current", base, 0.5), ("current", base, 1.0),
                            ("+lowrank", MS_FEATS, 0.5), ("+lowrank", MS_FEATS, 1.0), ("+lowrank", MS_FEATS, 0.7)]:
    acc = {"train": [0, 0], "test": [0, 0]}
    for hold in rows["recs"]:
        g = "test" if hold in rows["test_recs"] else "train"
        trn = pd.concat([ms[r] for r in rows["recs"] if r != hold]); tt = ms[hold]
        m = lgb.train(dict(T.PARAMS, **T.SMALL["lgb"]), lgb.Dataset(trn[feats], np.log1p(trn.y) - trn.lref), T.SMALL["rounds"])
        p = np.expm1(tt.lref + shrink * m.predict(tt[feats]))
        acc[g][0] += np.abs(p - tt.y).sum(); acc[g][1] += np.abs(tt.ref - tt.y).sum()
    print(f"{name:9s} shrink {shrink}", {k: round(a / b, 4) for k, (a, b) in acc.items()}, flush=True)
# low-rank estimate alone
for g in ("train", "test"):
    recs = [r for r in rows["recs"] if (r in rows["test_recs"]) == (g == "test")]
    d = pd.concat([ms[r] for r in recs]).dropna(subset=["lr_dev"])
    p = np.expm1(d.lref + d.lr_dev)
    print("lowrank alone", g, round(np.abs(p - d.y).sum() / np.abs(d.ref - d.y).sum(), 4))
