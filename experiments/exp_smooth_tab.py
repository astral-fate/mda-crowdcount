"""TabPFN trained on 3-min rolling-median labels vs raw labels (same contexts/features as the raw runs).
Test-day folds; scored on raw labels.
  python experiments/exp_smooth_tab.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/smooth_tab.pkl --out data/cache/smooth_tab_<v>.pkl --version <v>
  python experiments/exp_smooth_tab.py eval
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
import train as T
from common import TRAIN_CAMS
from features import FC_FEATS, MS_FEATS_V2, hidden_feats, hidden_future_feats

CACHE = C.CACHE.parent
rows = C.get_rows()
W = FI.W
SM = {r: w.rolling(3, center=True, min_periods=1).median() for r, w in W.items()}


def sm_lookup(S, cams, times, fallback):
    out = np.array([S[c].get(t, np.nan) if c in S.columns else np.nan for c, t in zip(cams, times)], float)
    return np.where(np.isnan(out), fallback, out)


def build():
    P = {}
    # forecast: same 5 context samples as exp_push bagging, labels smoothed
    for hold in rows["test_recs"]:
        trn = pd.concat([rows["fc"][r].assign(rec=r) for r in rows["recs"] if r != hold])
        ev = FI.fc_eval(hold)
        for s in range(5):
            smp = trn.sample(10000, random_state=100 + s)
            ys = np.concatenate([sm_lookup(SM[r], g.cam.values, (g.now + g.h).values, g.y.values) for r, g in smp.groupby("rec", sort=False)])
            smp = pd.concat([g for _, g in smp.groupby("rec", sort=False)])
            P[f"fc|{hold}|{s}"] = dict(Xtr=smp[FC_FEATS].values.astype("float32"), ytr=(np.log1p(ys) - smp.lref.values).astype("float32"),
                                       Xte=ev[FC_FEATS].values.astype("float32"))
    # hidden with I-M (v10 setup)
    for key, vis, htr, hte in FI.him_cases():
        parts = []
        for r in rows["recs"]:
            if r == key[0] or key[2] not in W[r].columns:
                continue
            h = FI.hidden_rows(W[r], key[2], vis, FI.prof, T.weekday_of(FI.rec, r))
            h = h[h.y.notna()]
            h["ys"] = sm_lookup(SM[r], [key[2]] * len(h), h.index.values, h.y.values)
            parts.append(h)
        h2 = pd.concat(parts)
        f = hidden_feats(vis)
        P[f"him|{key}"] = dict(Xtr=h2[f].values.astype("float32"), ytr=np.log1p(h2.ys.values).astype("float32"),
                               Xte=hte[f].values.astype("float32"))
    # hidden-future (single context, as the raw run)
    for key, vis, ftr, fte, _, _ in EM.hf_cases():
        f = hidden_future_feats(vis)
        others = [r for r in rows["recs"] if r != key[1] and (r, key[2], key[3]) in rows["hf"]]
        parts = []
        for r in others:
            g = rows["hf"][(r, key[2], key[3])]
            g = g.assign(ys=sm_lookup(SM[r], [key[3]] * len(g), (g.now + g.h).values, g.y.values))
            parts.append(g)
        g = pd.concat(parts)
        P[f"hf|{key}"] = dict(Xtr=g[f].values.astype("float32"), ytr=np.log1p(g.ys.values).astype("float32"),
                              Xte=fte[f].values.astype("float32"))
    # missing: same contexts as exp_missing_tabpfn; same-day labels smoothed on the eval-blanked table (no leak)
    frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
    others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
    for (hold, k), fr in frames.items():
        w = W[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, 40)
        wb = w.copy()
        for c, s, e in eg:
            wb.loc[s:e, c] = np.nan
        Sb = wb.rolling(3, center=True, min_periods=1).median()
        sd = fr["sd"].sample(min(8000, len(fr["sd"])), random_state=k)
        oth = pd.concat([v for r, v in others_by.items() if r != hold]).sample(2000, random_state=k)
        ys_sd = sm_lookup(Sb, sd.cam.values, sd.minute_of_day.values, sd.y.values)
        ys_ot = np.concatenate([sm_lookup(SM[r], g.cam.values, g.minute_of_day.values, g.y.values) for r, g in oth.groupby("rec", sort=False)])
        oth = pd.concat([g for _, g in oth.groupby("rec", sort=False)])
        ctx = pd.concat([sd, oth]); ys = np.r_[ys_sd, ys_ot]
        P[f"ms|{hold}|{k}"] = dict(Xtr=ctx[MS_FEATS_V2].values.astype("float32"), ytr=(np.log1p(ys) - ctx.lref.values).astype("float32"),
                                   Xte=fr["ev"][MS_FEATS_V2].values.astype("float32"))
    pickle.dump(P, open(CACHE / "smooth_tab.pkl", "wb"))
    print(len(P), "cases")


def evaluate():
    S = {v: pickle.load(open(CACHE / f"smooth_tab_{v}.pkl", "rb")) for v in ("v2", "latest")}
    B = {v: pickle.load(open(CACHE / f"push_bag_{v}.pkl", "rb")) for v in ("v2", "latest")}
    acc = {}
    def add(g, n, p, y, ref):
        ok = ~np.isnan(ref) & ~np.isnan(y)
        a = acc.setdefault(g, {}).setdefault(n, [0, 0]); a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
    for hold in rows["test_recs"]:
        ev = FI.fc_eval(hold)
        raw = np.expm1(ev.lref.values[:, None] + np.stack([B["v2"][f"fc|{hold}|{s}"] for s in range(5)], 1)).mean(1)
        smo = np.expm1(ev.lref.values[:, None] + np.stack([S["v2"][f"fc|{hold}|{s}"] for s in range(5)], 1)).mean(1)
        add("forecast (bag5 v2)", "raw", raw, ev.y.values, ev.ref.values); add("forecast (bag5 v2)", "smoothed", smo, ev.y.values, ev.ref.values)
    PH = {v: pickle.load(open(CACHE / f"tabpfn_fcim_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    for key, vis, htr, hte in FI.him_cases():
        rc, rk = EM.ref_cam(htr, hte, [c for c in TRAIN_CAMS if c not in key[1]])
        ref = (rk * np.expm1(hte[f"{rc}_x"])).values
        raw = np.mean([np.expm1(PH[v][f"him|{key}"]) for v in ("v2", "latest")], 0)
        smo = np.mean([np.expm1(S[v][f"him|{key}"]) for v in ("v2", "latest")], 0)
        for g in ["hidden all"] + (["hidden B/G/D"] if key[2] in ("cam_B", "cam_G", "cam_D") else []):
            add(g, "raw", raw, hte.y.values, ref); add(g, "smoothed", smo, hte.y.values, ref)
    PM = {v: pickle.load(open(CACHE / f"tabpfn_more_pred{s}.pkl", "rb")) for v, s in (("v2", ""), ("latest", "_latest"))}
    for key, vis, ftr, fte, htr, hte in EM.hf_cases():
        rc, rk = EM.ref_cam(htr, hte, vis)
        ref = rk * np.expm1(hte.set_index("tod")[f"{rc}_x"].reindex(fte.now).values)
        raw = np.mean([np.expm1(PM[v][str(key)]) for v in ("v2", "latest")], 0)
        smo = np.mean([np.expm1(S[v][f"hf|{key}"]) for v in ("v2", "latest")], 0)
        for g in ["hidden-future all"] + (["hidden-future B/G/D"] if key[3] in ("cam_B", "cam_G", "cam_D") else []):
            add(g, "raw", raw, fte.y.values, ref); add(g, "smoothed", smo, fte.y.values, ref)
    frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
    PMS = {v: pickle.load(open(CACHE / f"tabpfn_ms_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    for (hold, k), fr in frames.items():
        ev = fr["ev"]
        raw = np.expm1(ev.lref.values + np.mean([PMS[v][f"{hold}|{k}"] for v in ("v2", "latest")], 0))
        smo = np.expm1(ev.lref.values + np.mean([S[v][f"ms|{hold}|{k}"] for v in ("v2", "latest")], 0))
        add("missing (tab avg)", "raw", raw, ev.y.values, ev.ref.values); add("missing (tab avg)", "smoothed", smo, ev.y.values, ev.ref.values)
    out = {}
    for g, dd in acc.items():
        out[g] = {n: a / b for n, (a, b) in dd.items()}
        print(f"{g:22s}", {n: round(a / b, 4) for n, (a, b) in dd.items()})
    return out


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
