"""Hidden-future = hidden-camera mapping applied to FORECASTED visible cameras at now+h.
Only rows <= now are used (forecasts are made at now). Test-day folds."""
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
from features import FC_FEATS, PR_COLS, hidden_future_feats

rows = C.get_rows()
PS = dict(T.PARAMS, **T.SMALL["lgb"])
acc = {}
for hold in rows["test_recs"]:
    others = [r for r in rows["recs"] if r != hold]
    trn = pd.concat([rows["fc"][r] for r in others])
    mf = lgb.train(dict(T.PARAMS, **T.BIG["lgb"]), lgb.Dataset(trn[FC_FEATS], np.log1p(trn.y) - trn.lref), T.BIG["rounds"])
    fh = rows["fc"][hold].copy()
    fh["lp"] = fh.lref + mf.predict(fh[FC_FEATS])
    FP = fh.pivot_table(index=["now", "h"], columns="cam", values="lp")  # forecasted log level per visible cam
    for hid, tgt in C.SCEN:
        if (hold, hid, tgt) not in rows["hf"]:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        # contemporaneous hidden mapping on point values (+ prayer at the target minute)
        hs_f = [f"{v}_x" for v in vis] + ["tod", "sat"] + PR_COLS
        htr = pd.concat([rows["hid"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hid"]])
        mh = lgb.train(PS, lgb.Dataset(htr[hs_f], np.log1p(htr.y)), T.SMALL["rounds"])
        hte = rows["hid"][(hold, hid, tgt)]
        fte = rows["hf"][(hold, hid, tgt)]
        fte = fte[(fte.now - fte.now.min()) % C.EVAL_STEP == 0].copy()
        X = pd.DataFrame({f"{v}_x": FP[v].reindex(pd.MultiIndex.from_arrays([fte.now, fte.h])).values
                          if v in FP.columns else np.nan for v in vis}, index=fte.index)
        for c in ["tod", "sat"] + PR_COLS:
            X[c] = fte[c].values
        p_fv = np.expm1(mh.predict(X[hs_f]))
        f = hidden_future_feats(vis)
        ftr = pd.concat([rows["hf"][(r, hid, tgt)] for r in others if (r, hid, tgt) in rows["hf"]])
        md = lgb.train(PS, lgb.Dataset(ftr[f], np.log1p(ftr.y), weight=np.sqrt(ftr.y + 1)), T.SMALL["rounds"])
        p_d = np.expm1(md.predict(fte[f]))
        best = (1e18, None, 1)
        for v in vis:
            raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
            if ok.sum() < 50: continue
            k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
            e = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
            if e < best[0]: best = (e, v, k)
        ref = best[2] * np.expm1(hte.set_index("tod")[f"{best[1]}_x"].reindex(fte.now).values)
        y = fte.y.values
        ok = ~np.isnan(ref) & ~np.isnan(y) & ~np.isnan(p_fv)
        cands = {"direct": p_d, "via_forecast": p_fv}
        for w in (0.3, 0.5, 0.7):
            cands[f"direct+{w}via"] = (1 - w) * p_d + w * p_fv
        for n, p in cands.items():
            a = acc.setdefault(n, [0, 0]); a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    print("fold", hold, {n: round(a / b, 4) for n, (a, b) in acc.items()}, flush=True)
