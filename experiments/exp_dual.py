"""Second opinion for v12's non-forecast changes on the cv2 TEST-DAY folds (the test days' own released rows),
because the replica alone mis-ranked the forecast change (v12 public 0.745 vs v10 0.728).

  hidden-future: GBM with / without test-shaped (masked) rows; v10 blend (1/3 each) vs v12 blend (gbm .9 + latest .1)
  hidden       : GBM with / without masked rows; v10 blend (TabPFN v2/latest .5/.5) vs v12 (latest .8, v2 .1, gbm .1)

  python experiments/exp_dual.py
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import exp_tabpfn_more as EM
import exp_tabpfn_fc_hidIM as FI
import train as T
from common import TRAIN_CAMS
from features import hidden_feats, hidden_future_feats

CACHE = EM.CACHE
W, prof, rec, rows = FI.W, FI.prof, FI.rec, EM.rows
BANK = []  # per-row predictions, saved to data/cache/bank_testday_hid.pkl for the error analysis / stacker


def acc_add(acc, grp, cands, y, ref):
    ok = ~np.isnan(ref) & ~np.isnan(y)
    for n, p in cands.items():
        a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
        a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()


def show(acc):
    for grp, d in acc.items():
        print(f"{grp:22s}", {n: round(a / b, 4) for n, (a, b) in d.items()}, flush=True)


def hf():
    PM = {v: pickle.load(open(CACHE / f"tabpfn_more_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
    acc = {}
    for key, vis, ftr, fte, htr, hte in EM.hf_cases():
        _, hold, hid, tgt = key
        f = hidden_future_feats(vis)
        others = [r for r in rows["recs"] if r != hold]
        g0 = np.expm1(EM.ens(ftr[f], np.log1p(ftr.y), fte[f], np.sqrt(ftr.y + 1)))
        fm = T.build_hf_masked(W, rec, prof, others, tgt, vis, 20)
        ftr2 = pd.concat([ftr, fm], ignore_index=True)
        g1 = np.expm1(EM.ens(ftr2[f], np.log1p(ftr2.y), fte[f], np.sqrt(ftr2.y + 1)))
        t2, tl = np.expm1(PM["v2"][str(key)]), np.expm1(PM["latest"][str(key)])
        rc, rk = EM.ref_cam(htr, hte, vis)
        ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values)
        c = {"gbm": g0, "gbm+mask": g1, "tab_v2": t2, "tab_latest": tl,
             "v10 blend": (g0 + t2 + tl) / 3, "v10 blend, masked gbm": (g1 + t2 + tl) / 3,
             "v12 blend": .9 * g1 + .1 * tl, "gbm .5 + tabs .25": .5 * g1 + .25 * t2 + .25 * tl}
        acc_add(acc, "hidden-future all", c, fte.y.values, ref)
        if tgt in ("cam_B", "cam_G", "cam_D"):
            acc_add(acc, "hidden-future B/G/D", c, fte.y.values, ref)
        BANK.append(pd.DataFrame({"kind": "hidden-future", "day": hold, "cam": tgt, "now": fte.now.values, "h": fte.h.values,
                                  "tod": (fte.now + fte.h).values, "y": fte.y.values, "ref": ref, "gbm": g0, "gbm_mask": g1,
                                  "tabpfn_v2": t2, "tabpfn_latest": tl, "hid": "+".join(hid)}))
    show(acc)


def hidden():
    PH = {v: pickle.load(open(CACHE / f"tabpfn_fcim_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    acc = {}
    for key, vis_im, htr, hte in FI.him_cases():
        hold, hid, tgt = key
        vis = [c for c in TRAIN_CAMS if c not in hid]
        others = [r for r in rows["recs"] if r != hold]
        f = hidden_feats(vis)
        base = T.build_hidden(W, rec, prof, others, tgt, vis)
        hte8 = FI.hidden_rows(W[hold], tgt, vis, prof, T.weekday_of(rec, hold)).reindex(hte.index)
        g0 = np.expm1(EM.ens(base[f], np.log1p(base.y), hte8[f]))
        bm = pd.concat([base, T.build_hidden_masked(W, rec, prof, others, tgt, vis, 3)])
        g1 = np.expm1(EM.ens(bm[f], np.log1p(bm.y), hte8[f]))
        t2, tl = np.expm1(PH["v2"][f"him|{key}"]), np.expm1(PH["latest"][f"him|{key}"])
        rc, rk = EM.ref_cam(htr, hte, [c for c in TRAIN_CAMS if c not in hid])
        ref = (rk * np.expm1(hte[f"{rc}_x"])).values
        c = {"gbm": g0, "gbm+mask": g1, "tab_v2": t2, "tab_latest": tl, "v10 blend": .5 * t2 + .5 * tl,
             "v12 blend": .1 * t2 + .8 * tl + .1 * g1}
        acc_add(acc, "hidden all", c, hte.y.values, ref)
        if tgt in ("cam_B", "cam_G", "cam_D"):
            acc_add(acc, "hidden B/G/D", c, hte.y.values, ref)
        BANK.append(pd.DataFrame({"kind": "hidden", "day": hold, "cam": tgt, "tod": hte.index.values, "y": hte.y.values,
                                  "ref": ref, "gbm": g0, "gbm_mask": g1, "tabpfn_v2": t2, "tabpfn_latest": tl,
                                  "hid": "+".join(hid)}))
    show(acc)


if __name__ == "__main__":
    hf()
    hidden()
    pd.concat(BANK, ignore_index=True).to_pickle(CACHE / "bank_testday_hid.pkl")
