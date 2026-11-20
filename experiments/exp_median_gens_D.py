"""G74 (2026-11-20): median / trimmed mean instead of equal mean of the six TabPFN generations, camera D hidden.
Score is an absolute-error ratio, whose optimal point forecast is a median -> a median combiner is the natural candidate.
PRE-REGISTERED: median (primary) and trimmed mean (drop min+max, reported) vs equal mean on the 4 camera-D cells.
Bar: > 0.01 better on the D mean AND better in >= 3 of 4 D cells. B/G cells reported only. CPU, saved preds (G41).
  python experiments/exp_median_gens_D.py"""
from pathlib import Path
import numpy as np, pandas as pd
from exp_weighted_gens_D import cells, ROOT
def sc(cell, f):
    P, y, den = cell; return float(np.abs(f(P) - y).sum() / den)
F = {"mean": lambda P: P.mean(1), "median": lambda P: np.median(P, 1),
     "trim": lambda P: (P.sum(1) - P.max(1) - P.min(1)) / 4}
for nm in ["D", "BG"]:
    C = cells(pd.read_pickle(ROOT / "logs" / f"tabpfn_gen_{nm}_preds.pkl"))
    R = pd.DataFrame({k: {f"{r}/{c}": sc(v, f) for (r, c), v in C.items()} for k, f in F.items()})
    print(nm); print(R.round(4).to_string()); print("mean", R.mean().round(4).to_dict())
    print("better cells vs mean:", {k: int((R[k] < R["mean"]).sum()) for k in ["median", "trim"]}, "of", len(R))
