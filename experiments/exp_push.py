"""Push lower: (a) TabPFN bagging over context samples (forecast, hidden-future), (b) larger context for the
newest TabPFN (forecast), (c) longer leads/lags + 30-min smoothing for hidden TabPFN. Test-day folds.
  python experiments/exp_push.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/push_bag.pkl --out data/cache/push_bag_<v>.pkl --version <v>   (v2, latest)
  modal run modal_app/tabpfn_hidden.py --payload data/cache/push_big.pkl --out data/cache/push_big_latest.pkl --version latest
  python experiments/exp_push.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import cv2 as C
import exp_tabpfn_more as EM
import exp_tabpfn_fc_hidIM as FI
from common import TRAIN_CAMS
from features import FC_FEATS, hidden_feats, hidden_future_feats

CACHE = C.CACHE.parent
rows = C.get_rows()
NBAG = 5
LONG = (-60, -45, -30, 30, 45, 60)


def extend(h, vis):
    h = h.copy()
    new = []
    for v in vis:
        for L in LONG:
            h[f"{v}_c5_s{L}"] = h[f"{v}_c5"].shift(L); new.append(f"{v}_c5_s{L}")
        h[f"{v}_c30"] = np.log1p(np.expm1(h[f"{v}_x"]).rolling(30, center=True, min_periods=1).mean()); new.append(f"{v}_c30")
    return h, new




def build():
    bag, big = {}, {}
    for hold in rows["test_recs"]:
        trn = pd.concat([rows["fc"][r] for r in rows["recs"] if r != hold])
        ev = FI.fc_eval(hold)
        for s in range(NBAG):
            smp = trn.sample(10000, random_state=100 + s)
            bag[f"fc|{hold}|{s}"] = dict(Xtr=smp[FC_FEATS].values.astype("float32"),
                                        ytr=(np.log1p(smp.y) - smp.lref).values.astype("float32"),
                                        Xte=ev[FC_FEATS].values.astype("float32"))
        smp = trn.sample(30000, random_state=7)
        big[f"fc|{hold}"] = dict(Xtr=smp[FC_FEATS].values.astype("float32"),
                                 ytr=(np.log1p(smp.y) - smp.lref).values.astype("float32"),
                                 Xte=ev[FC_FEATS].values.astype("float32"), max_ctx=30000)
    for key, vis, ftr, fte, _, _ in EM.hf_cases():
        f = hidden_future_feats(vis)
        for s in range(NBAG):
            smp = ftr.sample(min(10000, len(ftr)), random_state=100 + s)
            bag[f"hf|{key}|{s}"] = dict(Xtr=smp[f].values.astype("float32"), ytr=np.log1p(smp.y.values).astype("float32"),
                                        Xte=fte[f].values.astype("float32"))
    # hidden with long leads/lags: shifts computed per recording inside hidden_rows frames (FI builds per recording)
    for key, vis, htr, hte in FI.him_cases():
        hte2, new = extend(hte, vis)
        tr_parts = []
        for r in rows["recs"]:
            if r == key[0]:
                continue
            w = FI.W[r]
            if key[2] not in w.columns:
                continue
            h = FI.hidden_rows(w, key[2], vis, FI.prof, FI.T.weekday_of(FI.rec, r))
            h, _ = extend(h, vis)
            tr_parts.append(h[h.y.notna()])
        htr2 = pd.concat(tr_parts)
        f = hidden_feats(vis) + new
        bag[f"hidx|{key}"] = dict(Xtr=htr2[f].values.astype("float32"), ytr=np.log1p(htr2.y.values).astype("float32"),
                                  Xte=hte2[f].values.astype("float32"))
    pickle.dump(bag, open(CACHE / "push_bag.pkl", "wb"))
    pickle.dump(big, open(CACHE / "push_big.pkl", "wb"))
    print("bag", len(bag), "big", len(big))


def evaluate():
    B = {v: pickle.load(open(CACHE / f"push_bag_{v}.pkl", "rb")) for v in ("v2", "latest")}
    G = pickle.load(open(CACHE / "push_big_latest.pkl", "rb"))
    d = pd.read_pickle(CACHE / "fc_blend_rows.pkl")
    add = []
    for hold in rows["test_recs"]:
        ev = FI.fc_eval(hold)[["now", "cam", "h", "lref"]].copy(); ev["rec"] = hold
        for v in ("v2", "latest"):
            ev[f"bag_{v}"] = np.expm1(ev.lref.values[:, None] + np.stack([B[v][f"fc|{hold}|{s}"] for s in range(NBAG)], 1)).mean(1)
        ev["big_latest"] = np.expm1(ev.lref + G[f"fc|{hold}"])
        add.append(ev.drop(columns="lref"))
    d = d.merge(pd.concat(add), on=["rec", "now", "cam", "h"])
    R = lambda g, p: round(np.abs(p - g.y).sum() / np.abs(g.ref - g.y).sum(), 4)
    for name, g in [("pooled", d)] + list(d.groupby("rec")):
        print("FORECAST", name[:8], {"tab_v2 single": R(g, g.tab_v2), "bag5 v2": R(g, g.bag_v2), "bag5 latest": R(g, g.bag_latest),
              "big30k latest": R(g, g.big_latest),
              "v10 blend": R(g, .1 * g.lgbm + .5 * g.chr + .4 * g.tab_v2),
              "blend bag v2": R(g, .1 * g.lgbm + .5 * g.chr + .4 * g.bag_v2),
              "blend bag v2+big": R(g, .1 * g.lgbm + .5 * g.chr + .2 * g.bag_v2 + .2 * g.big_latest)})
    PH = {v: pickle.load(open(CACHE / f"tabpfn_fcim_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    acc = {}
    for key, vis, htr, hte in FI.him_cases():
        rc, rk = EM.ref_cam(htr, hte, [c for c in TRAIN_CAMS if c not in key[1]])
        ref = (rk * np.expm1(hte[f"{rc}_x"])).values; y = hte.y.values; ok = ~np.isnan(ref)
        old = (np.expm1(PH["v2"][f"him|{key}"]) + np.expm1(PH["latest"][f"him|{key}"])) / 2
        new = (np.expm1(B["v2"][f"hidx|{key}"]) + np.expm1(B["latest"][f"hidx|{key}"])) / 2
        for grp in ["all"] + (["real B/G/D"] if key[2] in ("cam_B", "cam_G", "cam_D") else []):
            for n, p in (("v10 (I-M)", old), ("+long lags/c30", new), ("avg both", .5 * old + .5 * new)):
                a = acc.setdefault(f"HIDDEN {grp}", {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    PM = {v: pickle.load(open(CACHE / f"tabpfn_more_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
    for key, vis, ftr, fte, htr, hte in EM.hf_cases():
        rc, rk = EM.ref_cam(htr, hte, vis)
        ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values); y = fte.y.values
        ok = ~np.isnan(ref) & ~np.isnan(y)
        single = (np.expm1(PM["v2"][str(key)]) + np.expm1(PM["latest"][str(key)])) / 2
        bagged = np.mean([np.expm1(B[v][f"hf|{key}|{s}"]) for v in ("v2", "latest") for s in range(NBAG)], 0)
        for grp in ["all"] + (["real B/G/D"] if key[3] in ("cam_B", "cam_G", "cam_D") else []):
            for n, p in (("tab single", single), ("tab bag5", bagged)):
                a = acc.setdefault(f"HF {grp}", {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    for grp, dd in acc.items():
        print(f"{grp:20s}", {n: round(a / b, 4) for n, (a, b) in dd.items()})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
