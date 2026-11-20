"""Missing gaps v2: same-day correlation-weighted deviation features, evaluated in the realistic setup
(~40 eval gaps/round blanked first, same-day 12x300 simulated gaps x3 weight, no shrink, test-day folds).
Saves every frame to data/cache/ms_v2_frames.pkl for the TabPFN run (experiments/exp_missing_tabpfn.py)."""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import lowrank
import train as T
from common import ROOT, load, plaza_profile, wide
from features import MS_FEATS, MS_FEATS_V2, missing_rows

CACHE = ROOT / "data" / "cache"
TEST = ["20260918_1100", "20260919_1100"]
EVAL_ROUNDS, EVAL_GAPS, SD_ROUNDS, SD_GAPS = 4, 40, 12, 300
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))
P = dict(T.PARAMS, **T.SMALL["lgb"])

oth_path = CACHE / "ms_v2_others.pkl"
if oth_path.exists():
    others_by = pickle.load(open(oth_path, "rb"))
else:
    others_by = {}
    for r, w in W.items():
        parts = []
        for k in range(T.MISS_ROUNDS):
            T.RNG = np.random.default_rng(100 + k)
            parts.append(T.build_missing({r: w}, rec, prof, [r]))
        others_by[r] = pd.concat(parts, ignore_index=True)
        print("  others rows", r, len(others_by[r]), flush=True)
    pickle.dump(others_by, open(oth_path, "wb"))

frames, acc = {}, {}
for hold in TEST:
    wd = T.weekday_of(rec, hold)
    others = pd.concat([others_by[r] for r in W if r != hold], ignore_index=True)
    for k in range(EVAL_ROUNDS):
        w = W[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, EVAL_GAPS)
        wb = w.copy()
        for c, s, e in eg:
            wb.loc[s:e, c] = np.nan
        ev = missing_rows(wb, eg, prof, wd, truth=w, LR=lowrank.complete(wb))
        ev = ev[ev.y.notna() & ev.ref.notna()]
        sd = []
        for j in range(SD_ROUNDS):
            T.RNG = np.random.default_rng(5000 + 100 * k + j)
            g2 = T.simulate_gaps(wb, SD_GAPS)
            wb2 = wb.copy()
            for c, s, e in g2:
                wb2.loc[s:e, c] = np.nan
            d = missing_rows(wb2, g2, prof, wd, truth=wb, LR=lowrank.complete(wb2))
            sd.append(d[d.y.notna() & d.ref.notna()])
        sd = pd.concat(sd, ignore_index=True)
        frames[(hold, k)] = dict(sd=sd, ev=ev)
        d = pd.concat([others, sd], ignore_index=True)
        wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        for name, feats in (("base", MS_FEATS), ("+corr", MS_FEATS_V2)):
            m = lgb.train(P, lgb.Dataset(d[feats], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            p = np.expm1(ev.lref + m.predict(ev[feats])).values
            a = acc.setdefault(name, [0, 0])
            a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
        print("  ", hold, k, {n: round(a / b, 4) for n, (a, b) in acc.items()}, flush=True)
pickle.dump(frames, open(CACHE / "ms_v2_frames.pkl", "wb"))
print("FINAL", {n: round(a / b, 4) for n, (a, b) in acc.items()})
