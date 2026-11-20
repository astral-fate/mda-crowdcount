"""B: TabPFN as a third forecaster (with GBM + 4-seed Chronos).  C: TabPFN hidden with cameras I-M as inputs.
Test-day folds.
  python experiments/exp_tabpfn_fc_hidIM.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_fcim_payload.pkl --out data/cache/tabpfn_fcim_pred_<v>.pkl --version <v>
  python experiments/exp_tabpfn_fc_hidIM.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import train as T
import cv2 as C
from common import ALL_CAMS, TRAIN_CAMS, load, plaza_profile, wide
from features import FC_FEATS, hidden_feats, hidden_rows

CACHE = C.CACHE.parent
rows = C.get_rows()
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
prof = plaza_profile(wide(tr, rec))


def fc_eval(hold):
    d = rows["fc"][hold]
    return d[(d.now - d.now.min()) % C.EVAL_STEP == 0]


def him_cases():
    for hold in rows["test_recs"]:
        for hid, tgt in C.SCEN:
            if tgt not in W[hold].columns or W[hold][tgt].notna().sum() < 50:
                continue
            vis = [c for c in ALL_CAMS if c not in hid]
            built = {r: hidden_rows(W[r], tgt, vis, prof, T.weekday_of(rec, r)) for r in W if tgt in W[r].columns}
            built = {r: b[b.y.notna()] for r, b in built.items()}
            htr = pd.concat([b for r, b in built.items() if r != hold])
            yield (hold, hid, tgt), vis, htr, built[hold]


def build():
    P = {}
    for hold in rows["test_recs"]:
        trn = pd.concat([rows["fc"][r] for r in rows["recs"] if r != hold])
        trn = trn.sample(10000, random_state=0)
        ev = fc_eval(hold)
        P[f"fc|{hold}"] = dict(Xtr=trn[FC_FEATS].values.astype("float32"),
                               ytr=(np.log1p(trn.y) - trn.lref).values.astype("float32"),
                               Xte=ev[FC_FEATS].values.astype("float32"))
    for key, vis, htr, hte in him_cases():
        f = hidden_feats(vis)
        P[f"him|{key}"] = dict(Xtr=htr[f].values.astype("float32"), ytr=np.log1p(htr.y.values).astype("float32"),
                               Xte=hte[f].values.astype("float32"))
    pickle.dump(P, open(CACHE / "tabpfn_fcim_payload.pkl", "wb"))
    print(len(P), "cases", {k: len(v["Xte"]) for k, v in P.items() if k.startswith("fc")})


def evaluate():
    import exp_tabpfn_more as EM
    PR = {v: pickle.load(open(CACHE / f"tabpfn_fcim_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    PH = {v: pickle.load(open(CACHE / f"tabpfn_hidden_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
    # B: forecast
    from chronos_ft_tasks import preds_frame
    d = pd.read_pickle(CACHE / "chronos_cv_rows.pkl"); d = d[d.grp == "test"]
    names = ["mixup", "mixup_s1", "mixup_s2", "mixup_s3"]
    for n in names:
        p = pickle.load(open(CACHE / f"chronos_ft_pred_{n}.pkl", "rb"))
        d = d.merge(preds_frame(p, "ft", "eval").rename(columns={"ft": n}), on=["rec", "now", "cam", "h"], how="left")
    d["chr"] = d[names].mean(axis=1)
    tab = []
    for hold in rows["test_recs"]:
        ev = fc_eval(hold)[["now", "cam", "h", "lref"]].copy()
        ev["rec"] = hold
        for v in ("v2", "latest"):
            ev[f"tab_{v}"] = np.expm1(ev.lref + PR[v][f"fc|{hold}"])
        tab.append(ev.drop(columns="lref"))
    d = d.merge(pd.concat(tab), on=["rec", "now", "cam", "h"], how="left").dropna(subset=["lgbm", "chr", "tab_v2", "tab_latest"])
    d["tab"] = (d.tab_v2 + d.tab_latest) / 2
    b = np.abs(d.ref - d.y).sum()
    R = lambda p: round(np.abs(p - d.y).sum() / b, 4)
    print("FORECAST  gbm", R(d.lgbm), "chr", R(d.chr), "tab_v2", R(d.tab_v2), "tab_latest", R(d.tab_latest),
          "| gbm+chr", R(.5 * d.lgbm + .5 * d.chr), "| thirds", R((d.lgbm + d.chr + d.tab) / 3),
          "| .35/.4/.25", R(.35 * d.lgbm + .4 * d.chr + .25 * d.tab), "| chr+tab", R(.5 * d.chr + .5 * d.tab))
    for r, g in d.groupby("rec"):
        bb = np.abs(g.ref - g.y).sum(); RR = lambda p: round(np.abs(p - g.y).sum() / bb, 4)
        print("   ", r, "gbm+chr", RR(.5 * g.lgbm + .5 * g.chr), "thirds", RR((g.lgbm + g.chr + g.tab) / 3))
    # C: hidden with I-M
    acc = {}
    for key, vis, htr, hte in him_cases():
        base_vis = [c for c in TRAIN_CAMS if c not in key[1]]
        rc, rk = EM.ref_cam(htr, hte, base_vis)
        ref = (rk * np.expm1(hte[f"{rc}_x"])).values
        y = hte.y.values; ok = ~np.isnan(ref)
        c = {f"noIM {v}": np.expm1(PH[v][str(key)]) for v in ("v2", "latest")}
        c.update({f"IM {v}": np.expm1(PR[v][f"him|{key}"]) for v in ("v2", "latest")})
        c["noIM avg"] = (c["noIM v2"] + c["noIM latest"]) / 2
        c["IM avg"] = (c["IM v2"] + c["IM latest"]) / 2
        c["all4 avg"] = (c["noIM avg"] + c["IM avg"]) / 2
        for grp in ["all"] + (["real B/G/D"] if key[2] in ("cam_B", "cam_G", "cam_D") else []):
            for n, p in c.items():
                a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
                a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    for grp, dd in acc.items():
        print("HIDDEN", f"{grp:10s}", {n: round(a / b, 4) for n, (a, b) in dd.items()})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
