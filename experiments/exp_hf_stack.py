"""Hidden-future using out-of-fold causal hidden estimates as features (lit: forecast from the T2 estimate history)."""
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
from features import (HEST_FEATS, causal_hidden_feats, causal_hidden_rows, hest_features,
                      hidden_future_feats)

rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))
P = dict(T.PARAMS, **T.SMALL["lgb"])
CH = {}  # (rec, hid, tgt) -> causal rows
for (r, hid, tgt) in rows["hf"]:
    vis = [c for c in TRAIN_CAMS if c not in hid]
    CH[(r, hid, tgt)] = causal_hidden_rows(W[r], tgt, vis, prof, T.weekday_of(rec, r))


def est_for(target_rec, train_recs, hid, tgt, vis):
    f = causal_hidden_feats(vis)
    d = pd.concat([CH[(r, hid, tgt)] for r in train_recs])
    d = d[d.y.notna()]
    m = lgb.train(P, lgb.Dataset(d[f], np.log1p(d.y)), T.SMALL["rounds"])
    x = CH[(target_rec, hid, tgt)]
    return pd.Series(m.predict(x[f]), index=x.index)


acc = {k: {"train": [0, 0], "test": [0, 0]} for k in ("direct", "stack", "stack_only_hest")}
for (hold, hid, tgt), fte in rows["hf"].items():
    vis = [c for c in TRAIN_CAMS if c not in hid]
    others = [r for (r, h, t) in rows["hf"] if (h, t) == (hid, tgt) and r != hold]
    # out-of-fold estimates for each training recording, in-fold-free estimate for the held-out one
    trn = []
    for r in others:
        e = est_for(r, [o for o in others if o != r], hid, tgt, vis)
        trn.append(hest_features(rows["hf"][(r, hid, tgt)], e))
    trn = pd.concat(trn)
    tte = hest_features(fte[(fte.now - fte.now.min()) % C.EVAL_STEP == 0], est_for(hold, others, hid, tgt, vis))
    # reference: best scaled single visible camera's value at now (chosen on training hidden rows)
    htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
    best = (1e18, None, 1)
    for v in vis:
        raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
        if ok.sum() < 50: continue
        kk = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
        e_ = np.mean(np.abs(kk * raw[ok] - htr.y[ok]))
        if e_ < best[0]: best = (e_, v, kk)
    col = W[hold][best[1]] if best[1] in W[hold].columns else pd.Series(np.nan, index=W[hold].index)
    ref = best[2] * col.reindex(tte.now.values).values
    g = "test" if hold in rows["test_recs"] else "train"
    base = hidden_future_feats(vis)
    for name, f in (("direct", base), ("stack", base + HEST_FEATS), ("stack_only_hest", HEST_FEATS + ["h", "tod", "p_tgt", "p_d"])):
        m = lgb.train(P, lgb.Dataset(trn[f], np.log1p(trn.y)), T.SMALL["rounds"])
        p = np.expm1(m.predict(tte[f]))
        ok = ~np.isnan(ref) & tte.y.notna().values
        acc[name][g][0] += np.abs(p[ok] - tte.y.values[ok]).sum(); acc[name][g][1] += np.abs(ref[ok] - tte.y.values[ok]).sum()
for k, v in acc.items():
    print(f"{k:16s}", {g: round(a / b, 4) for g, (a, b) in v.items()})
