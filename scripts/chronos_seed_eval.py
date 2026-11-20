"""Validation score of each fine-tuned Chronos-2 seed and of the running mean (forecast rows, both test-day folds)."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

C = Path(__file__).resolve().parents[1] / "data" / "cache"
fs = [C / "chronos_ft_pred_mixup.pkl"] + [C / f"chronos_ft_pred_mixup_s{i}.pkl" for i in range(1, 8)]
fs = [f for f in fs if f.exists()]
P = [pickle.load(open(f, "rb")) for f in fs]
b = pd.read_pickle(C / "bank.pkl")
g = b[(b.kind == "forecast") & b.day.isin(list(P[0]))].copy()


def get(p, x):
    m = p[x.day]["ft"].get(("eval", x.day, int(x.now), x.cam))
    return np.nan if m is None else float(np.asarray(m).reshape(-1)[int(x.h) - 1])


M = np.array([[get(p, x) for x in g.itertuples()] for p in P])
ok = ~np.isnan(M).any(0); g = g[ok]; M = M[:, ok]
S = lambda p, k=slice(None): round(float(np.abs(p[k] - g.y.values[k]).sum() / g.refabs.values[k].sum()), 4)
print("rows", len(g), "| seeds", [f.stem.replace("chronos_ft_pred_mixup", "s0") for f in fs])
print("each seed", [S(m) for m in M])
for n in range(1, len(M) + 1):
    line = f"mean of first {n}: {S(M[:n].mean(0))}"
    for d in g.day.unique():
        k = (g.day == d).values
        line += f" | {d[:8]} {S(M[:n].mean(0), k)}"
    print(line)
