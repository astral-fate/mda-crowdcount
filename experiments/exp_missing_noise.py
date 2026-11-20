"""Noise-aware gate for missing gaps (docs/data_explained.md idea 5).

Minute jitter is ~3% on busy cameras and ~14% on quiet ones; on a jumpy camera the models may chase noise and plain
interpolation (the host reference) may be the better anchor. Gate the missing blend by how noisy the camera is THAT
DAY, measured from its released rows (known at test time; missing holes may use the whole released table), and let
interpolation ('ref') be one of the experts.

Bins compared, weights refit leave-one-day-out on the 4-day bank (simplex grid 0.1, bins < 30 rows fall back to the
camera-group weights of the same fold):
  group       : A-H / I-M                                  (= the production missing gate, refit per fold)
  level       : group x interpolation level (<40 / 40-150 / >150)
  noise       : group x relative minute noise of the camera that day (<5% / 5-10% / >10%)
  noise+len   : noise x gap length (<=10 / 11+)
each with and without 'ref' (linear interpolation) as an extra expert.
  python experiments/exp_missing_noise.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import error_analysis as E  # noqa: E402
import expert as X  # noqa: E402
import pipeline as P  # noqa: E402

DAYS = X.DAYS


def missing_frame():
    """missing rows of the bank + fine-tuned Chronos gap filler (same construction as scripts/eval_imputer.py)."""
    b = E.add_blends(pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl"))
    m = b[b.kind == "missing"].copy()
    m = m.merge(pd.read_pickle(ROOT / "data" / "cache" / "imp_td.pkl"), on=["day", "round", "cam", "tod"], how="left")
    rep = {}
    for tag, r in (("A", "20260911_1100"), ("B", "20260912_1100")):
        t = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "truth.csv")
        f = pd.read_csv(ROOT / "data" / "replica" / tag / "chronos_ms_ft.csv").merge(t[["id", "unit", "minute_of_day"]], on="id")
        for x in f.itertuples():
            rep[(r, x.unit, x.minute_of_day)] = x.chronos_ms_ft
    ri = m.src == "replica"
    m.loc[ri, "chronos_ms_ft"] = [rep.get((d, c, t), np.nan) for d, c, t in zip(m.day[ri], m.cam[ri], m.tod[ri])]
    m["chronos_ms_ft"] = m.chronos_ms_ft.fillna(m.ref).clip(lower=0)
    return m.reset_index(drop=True)


def released_noise():
    """relative minute noise per (day, camera) from the RELEASED rows of that day (same function as production)."""
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    parts = [te[te.id.isna()]]
    for tag in ("A", "B"):
        t = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "test.csv")
        parts.append(t[t.id.isna()])
    return P.released_noise(pd.concat(parts))


def fit_gate(m, cols, edges=(0.05, 0.10)):
    """production gate: weights per (group x noise bin) fit on all 4 days; small bins take their group's weights."""
    Pm, y = m[cols].values, m.y.values
    bn, grp = bins(m, "noise").values, m.cam_grp.values
    wg = {g: X.fit_weights(Pm[grp == g], y[grp == g]) for g in np.unique(grp)}
    W = {}
    for g in ("A-H", "I-M"):
        for lv in ("calm", "mid", "jumpy"):
            s = bn == f"{g}|{lv}"
            w = X.fit_weights(Pm[s], y[s]) if s.sum() >= 30 else wg[g]
            W[f"{g}|{lv}"] = {c: round(float(v), 2) for c, v in zip(cols, w)}
    out = {"kind": "missing", "by": "camera group x released minute noise of the camera that day",
           "noise_edges": list(edges), "weights": W,
           "note": "experiments/exp_missing_noise.py; LODO on the 4-day bank: per-fold group gate 0.7618 -> 0.7543, "
                   "better on 4/4 held-out days; ref = linear interpolation (the host reference)"}
    path = ROOT / "models" / "expert" / "missing_gate_noise.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path.relative_to(ROOT), json.dumps(W))


def bins(m, scheme):
    grp = m.cam_grp
    if scheme == "group":
        return grp
    if scheme == "level":
        return grp + "|" + pd.cut(m.ref, [-1, 40, 150, 1e9], labels=["lo", "mid", "hi"]).astype(str)
    nz = grp + "|" + pd.cut(m.noise, [-1, 0.05, 0.10, 9], labels=["calm", "mid", "jumpy"]).astype(str)
    if scheme == "noise":
        return nz
    return nz + "|" + pd.cut(m.glen, [0, 10, 99], labels=["short", "long"]).astype(str)


def lodo(m, cols, scheme):
    P, y = m[cols].values, m.y.values
    bn = bins(m, scheme).values
    grp = m.cam_grp.values
    pred = np.full(len(m), np.nan)
    for d in DAYS:
        te = (m.day == d).values
        tr = ~te
        wg = {g: X.fit_weights(P[tr & (grp == g)], y[tr & (grp == g)]) for g in np.unique(grp)}
        for k in np.unique(bn[te]):
            mte = te & (bn == k)
            mtr = tr & (bn == k)
            g0 = grp[mte][0]
            w = X.fit_weights(P[mtr], y[mtr]) if mtr.sum() >= 30 else wg[g0]
            pred[mte] = P[mte] @ w
    return pred


def report(m, pred):
    err = np.abs(pred - m.y.values)
    r = {"pooled": err.sum() / m.refabs.sum()}
    for d in DAYS:
        k = (m.day == d).values
        r[d[4:8]] = err[k].sum() / m.refabs.values[k].sum()
    r["wins"] = None
    return r


if __name__ == "__main__":
    m = missing_frame()
    nz = released_noise()
    m["noise"] = [nz.get((d, c), np.nan) for d, c in zip(m.day, m.cam)]
    print("rows", len(m), "| noise coverage", round(float(m.noise.notna().mean()), 3))
    print("relative noise by camera (median over days):",
          m.groupby("cam").noise.median().round(3).to_dict())
    base_cols = ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms_ft"]
    gate = {"A-H": {"gbm": .4, "tabpfn_latest": .4, "chronos_ms_ft": .2}, "I-M": {"chronos_ms_ft": 1.0}}
    prod = np.array([sum(w * r[c] for c, w in gate[r.cam_grp].items()) for _, r in m.iterrows()])
    res = {"production gate (fit on all 4 days)": report(m, prod), "interpolation only (ref)": report(m, m.ref.values)}
    base = None
    for scheme in ("group", "level", "noise", "noise+len"):
        for with_ref in (False, True):
            cols = base_cols + (["ref"] if with_ref else [])
            p = lodo(m, cols, scheme)
            name = f"{scheme}{' +interp' if with_ref else ''}"
            res[name] = report(m, p)
            if scheme == "group" and not with_ref:
                base = res[name]
    for name, r in res.items():
        r["wins"] = sum(r[d[4:8]] < base[d[4:8]] - 1e-9 for d in DAYS)
    print("\n=== missing, leave-one-day-out (wins = held-out days better than the per-fold group gate)")
    print(pd.DataFrame(res).T.to_string(float_format=lambda v: f"{v:.4f}"))
    fit_gate(m, base_cols + ["ref"])
