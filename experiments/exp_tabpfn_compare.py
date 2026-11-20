"""TabPFN v2 vs latest (Prior Labs licensed) vs GBM, all three hole kinds, test-day folds, fixed reference."""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import exp_tabpfn_hidden as EH
import exp_tabpfn_more as EM
from features import MS_FEATS, hidden_feats, hidden_future_feats

C = EH.CACHE
PH = {v: pickle.load(open(C / f"tabpfn_hidden_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
PM = {v: pickle.load(open(C / f"tabpfn_more_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
acc = {}


def add(grp, cands, y, ref):
    ok = ~np.isnan(ref) & ~np.isnan(y)
    for n, p in cands.items():
        a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
        a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()


for key, vis, htr, hte in EH.cases():
    f = hidden_feats(vis)
    g = np.expm1(EM.ens(htr[f], np.log1p(htr.y), hte[f]))
    t2, tl = np.expm1(PH["v2"][str(key)]), np.expm1(PH["latest"][str(key)])
    rc, rk = EM.ref_cam(htr, hte, vis)
    ref = (rk * np.expm1(hte[f"{rc}_x"])).values
    c = {"gbm": g, "v2": t2, "latest": tl, "v2+latest": .5 * t2 + .5 * tl, "0.2gbm+0.4v2+0.4latest": .2 * g + .4 * t2 + .4 * tl}
    add("hidden all", c, hte.y.values, ref)
    if key[2] in ("cam_B", "cam_G", "cam_D"):
        add("hidden B/G/D", c, hte.y.values, ref)
for key, vis, ftr, fte, htr, hte in EM.hf_cases():
    f = hidden_future_feats(vis)
    g = np.expm1(EM.ens(ftr[f], np.log1p(ftr.y), fte[f], np.sqrt(ftr.y + 1)))
    t2, tl = np.expm1(PM["v2"][str(key)]), np.expm1(PM["latest"][str(key)])
    rc, rk = EM.ref_cam(htr, hte, vis)
    ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values)
    c = {"gbm": g, "v2": t2, "latest": tl, "gbm+latest": .5 * g + .5 * tl, "gbm+v2+latest": (g + t2 + tl) / 3}
    add("hidden-future all", c, fte.y.values, ref)
    if key[3] in ("cam_B", "cam_G", "cam_D"):
        add("hidden-future B/G/D", c, fte.y.values, ref)
for key, trn, te in EM.ms_cases():
    lg = EM.ens(trn[MS_FEATS], np.log1p(trn.y) - trn.lref, te[MS_FEATS], np.sqrt(trn.ref + 1))
    l2, ll = PM["v2"][str(key)], PM["latest"][str(key)]
    c = {"gbm s.5": np.expm1(te.lref + .5 * lg), "v2 s.5": np.expm1(te.lref + .5 * l2),
         "latest s.5": np.expm1(te.lref + .5 * ll), "latest s1": np.expm1(te.lref + ll),
         "gbm+latest s.5": np.expm1(te.lref + .25 * lg + .25 * ll)}
    add("missing (dense)", c, te.y.values, te.ref.values)
for grp, d in acc.items():
    print(f"{grp:20s}", {n: round(a / b, 4) for n, (a, b) in d.items()}, flush=True)
