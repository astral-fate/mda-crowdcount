"""Train on denoised labels (centred rolling median of the true counts), score on raw labels. Test-day folds."""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import TRAIN_CAMS, load, wide
from features import FC_FEATS, MS_FEATS_V2, hidden_feats

rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
SM = {k: {r: w.rolling(k, center=True, min_periods=1).median() for r, w in W.items()} for k in (3, 5)}


def smooth_y(d, r, k, cam_col="cam", t_col=None):
    S = SM[k][r]
    t = d[t_col].values if t_col else d.index.values
    cams = d[cam_col].values if cam_col else None
    out = np.empty(len(d))
    for c in np.unique(cams):
        m = cams == c
        out[m] = S[c].reindex(t[m]).values if c in S.columns else np.nan
    return np.where(np.isnan(out), d.y.values, out)


acc = {}
def add(grp, n, p, y, ref):
    ok = ~np.isnan(ref) & ~np.isnan(y)
    a = acc.setdefault(grp, {}).setdefault(n, [0, 0]); a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()

for hold in rows["test_recs"]:
    others = [r for r in rows["recs"] if r != hold]
    # forecast
    parts = []
    for r in others:
        d = rows["fc"][r].copy(); d["tgt"] = d.now + d.h
        for k in (3, 5):
            d[f"ys{k}"] = smooth_y(d, r, k, "cam", "tgt")
        parts.append(d)
    trn = pd.concat(parts); te_ = rows["fc"][hold]; te_ = te_[(te_.now - te_.now.min()) % C.EVAL_STEP == 0]
    for n, ycol in (("raw", "y"), ("median3", "ys3"), ("median5", "ys5")):
        m = lgb.train(dict(T.PARAMS, **T.BIG["lgb"]), lgb.Dataset(trn[FC_FEATS], np.log1p(trn[ycol]) - trn.lref), T.BIG["rounds"])
        add("forecast", n, np.expm1(te_.lref + m.predict(te_[FC_FEATS])).values, te_.y.values, te_.ref.values)
    # hidden (real B/G/D only)
    for hid, tgt in C.SCEN:
        if tgt not in ("cam_B", "cam_G", "cam_D") or (hold, hid, tgt) not in rows["hid"]:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        hp = []
        for r in others:
            if (r, hid, tgt) not in rows["hid"]: continue
            h = rows["hid"][(r, hid, tgt)].copy(); h["cam"] = tgt
            for k in (3, 5): h[f"ys{k}"] = smooth_y(h, r, k, "cam")
            hp.append(h)
        htr = pd.concat(hp); hte = rows["hid"][(hold, hid, tgt)]
        best = (1e18, None, 1)
        for v in vis:
            if hte[f"{v}_x"].notna().mean() < .5: continue
            raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
            kk = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6); e = np.mean(np.abs(kk * raw[ok] - htr.y[ok]))
            if e < best[0]: best = (e, v, kk)
        ref = (best[2] * np.expm1(hte[f"{best[1]}_x"])).values
        for n, ycol in (("raw", "y"), ("median3", "ys3"), ("median5", "ys5")):
            m = lgb.train(dict(T.PARAMS, **T.SMALL["lgb"]), lgb.Dataset(htr[hidden_feats(vis)], np.log1p(htr[ycol])), T.SMALL["rounds"])
            add("hidden B/G/D", n, np.expm1(m.predict(hte[hidden_feats(vis)])), hte.y.values, ref)
    print("fold", hold, {g: {n: round(a / b, 4) for n, (a, b) in dd.items()} for g, dd in acc.items()}, flush=True)
