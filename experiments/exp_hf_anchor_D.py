"""G70 (2026-11-20): LEVEL ANCHOR for Saturday camera D hidden-future from the six-generation HIDDEN model at `now`.
Why: hidden-future error is mostly LEVEL (G1: hf 0.559 -> 0.284 if the level were known), and our best estimator of
camera D's level at a minute is the six-TabPFN-generation hidden model (D rehearsals 0.583). At an hf origin the other
cameras ARE released up to `now`, so the hidden model's estimate of D at minutes now-2..now uses only inputs <= now
(allowed for hidden-future). Production hf = GBM alone; it never sees this estimate.
  A   = mean six-gen hidden prediction of D at minutes now-2..now (inputs: other cameras at those minutes)
  G1  = mean hf GBM prediction at h = 1..3 (the GBM's own starting level)
PRE-REGISTERED (written before running): candidate lvl50 = gbm(h) * (A / G1) ** 0.5.
  Bar: lvl50 beats gbm by > 0.01 on the 4-cell D mean (rehearsals B, C, F, Fri18 = bank_v2 hf rows of camera D)
  AND in >= 3/4 cells. Reported only: lvl100 (full anchor), persist (A for every h), blend .3/.5 of gbm and persist.
  python experiments/exp_hf_anchor_D.py
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))


def main():
    import torch
    from features import hidden_feats
    import exp_pooled_hidden as EP
    from exp_perday_median import predict
    from exp_hidden_residual_transfer import MODES
    from exp_tabpfn_generations import GENS, make
    tgts, reh = MODES["D"]
    EP.TGTS, EP.REH = tgts, reh
    bank = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    bank = bank[(bank.kind == "hidden-future") & (bank.cam == "cam_D")].dropna(subset=["y", "ref", "gbm"])
    models = {g: make(g) for g in GENS}
    rows, t0 = [], time.time()
    for name in reh:
        copy = reh[name][2]
        hb = bank[bank["copy"] == copy].copy()
        prod, _, _, _, vis = EP.build(name)
        f = hidden_feats(vis)
        trn, tst = prod["cam_D"]
        nows = sorted(hb.now.astype(int).unique())
        mins = sorted({m for n in nows for m in (n - 2, n - 1, n)})
        q = tst.reindex(mins)
        ok = q[f].notna().any(axis=1).values
        Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
        P = []
        for g in GENS:
            P.append(np.clip(np.expm1(predict(models[g], Xtr, ytr, q[f].values.astype("float32"))), 0, None))
            torch.cuda.empty_cache()
        est = pd.Series(np.mean(P, 0), index=mins)
        est[~ok] = np.nan
        A = {n: est.reindex([n - 2, n - 1, n]).mean() for n in nows}
        hb["A"] = hb.now.astype(int).map(A)
        g1 = hb[hb.h <= 3].groupby("now").gbm.mean()
        hb["G1"] = hb.now.map(g1)
        r = (hb.A / hb.G1).where(hb.A.notna() & (hb.G1 > 0), 1.0)
        V = {"gbm": hb.gbm, "lvl50": hb.gbm * r ** 0.5, "lvl100": hb.gbm * r,
             "persist": hb.A.fillna(hb.gbm)}
        V["blend30"] = 0.7 * V["gbm"] + 0.3 * V["persist"]
        V["blend50"] = 0.5 * V["gbm"] + 0.5 * V["persist"]
        den = np.abs(hb.ref - hb.y).sum()
        res = {k: float(np.abs(v - hb.y).sum() / den) for k, v in V.items()}
        rows.append(dict(rehearsal=name, origins=len(nows), anchored=int(hb.A.notna().groupby(hb.now).first().sum()),
                         ratio_med=round(float(r.median()), 3), **res))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f"({time.time() - t0:.0f}s)",
              flush=True)
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    V = ["gbm", "lvl50", "lvl100", "persist", "blend30", "blend50"]
    print(R[V].mean().round(4).to_string())
    d, w = R.lvl50.mean() - R.gbm.mean(), int((R.lvl50 < R.gbm).sum())
    print(f"VERDICT G70 lvl50 vs gbm {d:+.4f}, better in {w}/4 D cells -> "
          + ("PASS" if d < -0.01 and w >= 3 else "FAIL") + " (bar: < -0.01 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "hf_anchor_D.csv", index=False)


if __name__ == "__main__":
    main()
