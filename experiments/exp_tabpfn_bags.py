"""SPIKE (throwaway), item-3 gate 2: does the TabPFN v2 forecaster improve with more bags (random 10k-row contexts
averaged) or a bigger context? Production: 5 bags x 10,000 rows, 3-min smoothed target. Judged on Sat-19 fold + copy B
(rows from exp_window_tabpfn.build). Predictions are averaged in log space.
  python experiments/exp_tabpfn_bags.py
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
from exp_d_specialist import tabpfn_version  # noqa: E402
from exp_window_tabpfn import build  # noqa: E402
from features import FC_FEATS  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402


def main():
    t0 = time.time(); out = []
    for name in ("Sat19", "B"):
        trn, tst, b = build(name)
        # production-style smoothed target: 3-minute centred mean of y inside each window
        trn = trn.sort_values(["rec", "now", "cam", "h"]).reset_index(drop=True)
        ys = trn.groupby(["rec", "now", "cam"]).y.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
        X, Xte = trn[FC_FEATS].values.astype("float32"), tst[FC_FEATS].values.astype("float32")
        den = np.abs(b.ref - b.y).sum(); sc = lambda p: np.abs(p - b.y.values).sum() / den
        res = {"bank (prod 5 bags)": sc(b.tabpfn_v2.values)}
        # Sat19 first pass: raw x1 0.5453, smooth x1 0.5478, smooth x5 0.5511 -> bagging adds nothing; only context size left
        # production target (src/pipeline.py stage_tabpfn): log1p(y) - lref = log change vs the last value; the
        # prediction is lref + that. Level targets (first pass): 10k 0.545/0.579, 20k 0.541/0.572, 30k 0.541 (Sat19/B).
        for label, y, cap, nb in (("ratio y, 10k x1", trn.y, 10000, 1), ("ratio y, 20k x1", trn.y, 20000, 1)):
            ytr = (np.log1p(y.values) - trn.lref.values).astype("float32")
            lps = [tabpfn_version(X, ytr, Xte, ModelVersion.V2, seed=s, cap=cap) + tst.lref.values for s in range(nb)]
            res[label] = sc(np.clip(np.expm1(np.mean(lps, axis=0)), 0, None))
            print(f"  {name:6s} {label:18s} {res[label]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        out.append({"test": name, **res})
    R = pd.DataFrame(out).set_index("test"); print("\n" + R.round(4).to_string()); R.to_csv(ROOT / "logs" / "tabpfn_bags.csv")


if __name__ == "__main__":
    main()
