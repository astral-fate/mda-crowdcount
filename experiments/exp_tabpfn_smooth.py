"""SPIKE (throwaway), item-3 gate 3: production smooths the TabPFN forecast labels (3-min window). Raw vs smoothed labels,
ratio target (production's), 10k context, several seeds, on copy B and the Sat-19 fold.
  python experiments/exp_tabpfn_smooth.py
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
    for name, seeds in (("B", (0, 1, 2)), ("Sat19", (0, 1))):
        trn, tst, b = build(name)
        trn = trn.sort_values(["rec", "now", "cam", "h"]).reset_index(drop=True)
        ys = trn.groupby(["rec", "now", "cam"]).y.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
        X, Xte = trn[FC_FEATS].values.astype("float32"), tst[FC_FEATS].values.astype("float32")
        den = np.abs(b.ref - b.y).sum(); sc = lambda p: np.abs(p - b.y.values).sum() / den
        res = {"bank (prod)": sc(b.tabpfn_v2.values)}
        for label, y in (("raw", trn.y), ("smooth", ys)):
            ytr = (np.log1p(y.values) - trn.lref.values).astype("float32")
            lps = [tabpfn_version(X, ytr, Xte, ModelVersion.V2, seed=s, cap=10000) + tst.lref.values for s in seeds]
            for i, lp in enumerate(lps):
                res[f"{label} seed{seeds[i]}"] = sc(np.clip(np.expm1(lp), 0, None))
            res[f"{label} mean of {len(seeds)}"] = sc(np.clip(np.expm1(np.mean(lps, axis=0)), 0, None))
            print(f"  {name:6s} {label:7s}", {k: round(v, 4) for k, v in res.items() if k.startswith(label)}, f"({time.time() - t0:.0f}s)", flush=True)
        out.append({"test": name, **res})
    R = pd.DataFrame(out).set_index("test"); print("\n" + R.round(4).to_string()); R.to_csv(ROOT / "logs" / "tabpfn_smooth.csv")


if __name__ == "__main__":
    main()
