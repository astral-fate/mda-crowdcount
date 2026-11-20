"""G33: partner single-minute surprise for MISSING holes (TrafficFlowBench state_v3 idea; docs/ieee_lessons.md).
Minute noise is white in time (lag-1 -0.58) and shared only between overlapping views (A-E 0.72, E-F 0.41, B-G 0.39,
A-F 0.32). Feature p_loo = partner's log value at minute t minus the mean of its log values at t-1 and t+1, read from
the gap-blanked table (partner minutes inside any simulated/eval gap of the same frame are unavailable).
Same frames, weights and LightGBM as experiments/exp_missing_v2.py (test-day folds, 4 eval rounds each).
  python experiments/exp_missing_partner.py
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
from common import ROOT, load, wide
from features import MS_FEATS_V2

CACHE = ROOT / "data" / "cache"
PARTNER = {"cam_A": ("cam_E", 0.72), "cam_E": ("cam_A", 0.72), "cam_F": ("cam_E", 0.41),
           "cam_B": ("cam_G", 0.39), "cam_G": ("cam_B", 0.39)}
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
LW = {r: np.log1p(w.reindex(range(int(w.index.min()), int(w.index.max()) + 1))) for r, w in W.items()}
P = dict(T.PARAMS, **T.SMALL["lgb"])


def add_partner(d, r, blanked):
    """blanked: set of (cam, minute) unavailable in this frame."""
    L = LW[r]
    out = np.full(len(d), np.nan)
    for j, (c, t) in enumerate(zip(d.cam.values, d.minute_of_day.values)):
        if c not in PARTNER:
            continue
        p = PARTNER[c][0]
        if p not in L.columns or any((p, t + k) in blanked for k in (-1, 0, 1)):
            continue
        v = [L[p].get(t + k, np.nan) for k in (-1, 0, 1)]
        if not np.isnan(v).any():
            out[j] = v[1] - 0.5 * (v[0] + v[2])
    return d.assign(p_loo=out)


def blank_set(*frames):
    return {(c, int(t)) for f in frames for c, t in zip(f.cam.values, f.minute_of_day.values)}


others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
others_by = {r: add_partner(o, r, blank_set(o)) for r, o in others_by.items()}
acc, per_cam = {}, []
for (hold, k), fr in frames.items():
    ev = add_partner(fr["ev"], hold, blank_set(fr["ev"]))
    sd = add_partner(fr["sd"], hold, blank_set(fr["ev"], fr["sd"]))
    others = pd.concat([others_by[r] for r in W if r != hold], ignore_index=True)
    d = pd.concat([others, sd], ignore_index=True)
    wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
    for name, feats in (("v2", MS_FEATS_V2), ("v2+p_loo", MS_FEATS_V2 + ["p_loo"])):
        ps = []
        for seed in (0, 1, 2):
            m = lgb.train(dict(P, seed=seed, bagging_seed=seed, feature_fraction_seed=seed),
                          lgb.Dataset(d[feats], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            ps.append(m.predict(ev[feats]))
        p = np.expm1(ev.lref + np.mean(ps, 0)).values
        a = acc.setdefault(name, [0, 0])
        a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
        per_cam.append(pd.DataFrame({"name": name, "cam": ev.cam.values, "e": np.abs(p - ev.y.values),
                                     "r": np.abs(ev.ref.values - ev.y.values), "has": ev.p_loo.notna().values}))
    print("  ", hold, k, {n: round(a / b, 4) for n, (a, b) in acc.items()}, flush=True)
print("FINAL", {n: round(a / b, 4) for n, (a, b) in acc.items()})
C = pd.concat(per_cam)
g = C.groupby(["name", "has"])[["e", "r"]].sum()
print("rows WITH a partner value vs without:\n", (g.e / g.r).round(4).unstack("name").to_string())
print("share of eval rows with a partner value:", round(C[C.name == "v2"].has.mean(), 3))
