"""G65 (2026-11-19): value-conditioned (peak / quiet) residual calibration of Saturday camera D hidden predictions.
Base prediction p = equal mean of the six TabPFN generations (production members), saved rehearsal predictions
(logs/tabpfn_gen_{D,BG}_preds.pkl). CPU only. Cell score = sum|p - y| / sum|ref - y|.

Busy/quiet is measured RELATIVE to each cell's own level: r = p / mean(p over the cell's day).
PRE-REGISTERED (written before running):
  primary  bins_s50: 5 bins of r (<0.5, 0.5-0.8, 0.8-1.2, 1.2-1.6, >=1.6); per bin a scale s = the p-weighted median of
           y/p (the MAE-optimal single scale), fit on the other 3 D rehearsals + all 8 B/G cells, shrunk halfway to 1:
           p' = p * (1 + 0.5 (s - 1)). Scored leave-one-D-rehearsal-out.
  reported only: bins_s100 (no shrink), iso_s50 / iso_s100 (isotonic fit of y/mean_p on r), D-only fits.
  Bar: bins_s50 beats equal by > 0.01 on the 4-cell D mean AND better in >= 3 of 4 D cells. Otherwise FAIL.
  python experiments/exp_peak_calib_D.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]
EDGES = [0.5, 0.8, 1.2, 1.6]


def cells(df):
    out = {}
    for k, g in df.groupby(["rehearsal", "cam"]):
        p = g[GENS].values.mean(1)
        out[k] = dict(p=p, y=g.y.values, r=p / p.mean(), m=p.mean(), den=np.abs(g.ref.values - g.y.values).sum())
    return out


def sc(c, p):
    return float(np.abs(p - c["y"]).sum() / c["den"])


def wmedian(v, w):
    o = np.argsort(v); v, w = v[o], w[o]; cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, cw[-1] / 2)])


def fit_bins(train):
    r = np.concatenate([c["r"] for c in train]); p = np.concatenate([c["p"] for c in train]); y = np.concatenate([c["y"] for c in train])
    b = np.digitize(r, EDGES); ok = p > 1e-6
    return np.array([wmedian(y[ok & (b == i)] / p[ok & (b == i)], p[ok & (b == i)]) if (ok & (b == i)).sum() > 20 else 1.0
                     for i in range(len(EDGES) + 1)])


def apply_bins(c, s, lam):
    return c["p"] * (1 + lam * (s[np.digitize(c["r"], EDGES)] - 1))


def fit_iso(train):
    r = np.concatenate([c["r"] for c in train]); t = np.concatenate([c["y"] / c["m"] for c in train])
    return IsotonicRegression(out_of_bounds="clip").fit(r, t)


def apply_iso(c, iso, lam):
    return np.clip(c["p"] + lam * (iso.predict(c["r"]) * c["m"] - c["p"]), 0, None)


def main():
    D = cells(pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl"))
    BG = cells(pd.read_pickle(ROOT / "logs" / "tabpfn_gen_BG_preds.pkl"))
    rows = []
    for k in D:
        oth = [D[j] for j in D if j != k]; tr = oth + list(BG.values()); c = D[k]
        s, sD, iso = fit_bins(tr), fit_bins(oth), fit_iso(tr)
        rows.append(dict(rehearsal=k[0], equal=sc(c, c["p"]), bins_s50=sc(c, apply_bins(c, s, .5)),
                         bins_s100=sc(c, apply_bins(c, s, 1)), binsD_s50=sc(c, apply_bins(c, sD, .5)),
                         iso_s50=sc(c, apply_iso(c, iso, .5)), iso_s100=sc(c, apply_iso(c, iso, 1)),
                         scales=" ".join(f"{x:.2f}" for x in s)))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows); V = ["equal", "bins_s50", "bins_s100", "binsD_s50", "iso_s50", "iso_s100"]
    print(R.round(4).to_string(index=False)); print(R[V].mean().round(4).to_string())
    print("wins vs equal:", {v: int((R[v] < R.equal).sum()) for v in V[1:]})
    d, w = R.bins_s50.mean() - R.equal.mean(), int((R.bins_s50 < R.equal).sum())
    print(f"VERDICT G65 bins_s50 vs equal {d:+.4f}, better in {w}/4 D cells -> " + ("PASS" if d < -0.01 and w >= 3 else "FAIL")
          + " (bar: < -0.01 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "peak_calib_D.csv", index=False)


if __name__ == "__main__":
    main()
