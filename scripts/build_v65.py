"""v65s10final = v64s10final (0.643) + gap L 15:38 x0.90 rows of lbg_L1538_dn (0.699 vs v54 0.701, -0.002; x1.10 was +0.006)
+ forecast origin 11:22 x0.90 rows of lbf_1122_dn (0.698, -0.003; x1.10 was +0.007). Disjoint Friday rows; Saturday = G61.
Expected ~0.638.   python scripts/build_v65.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, FRI, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
a, l, f, v54 = rd("v64s10final"), rd("lbg_L1538_dn"), rd("lbf_1122_dn"), rd("v54")
ml, mf = (l - v54).abs() > 1e-3, (f - v54).abs() > 1e-3
assert set(h[ml].unit) == {"cam_L"} and mf.sum() > 0 and not (ml & mf).any()
for m, n in ((ml, "L"), (mf, "fc1122")):
    assert ((a[m] - v54[m]).abs() < 1e-3).all(), f"{n} rows of the base differ from v54"
print("rows: L", int(ml.sum()), "forecast 11:22", int(mf.sum()), "units", sorted(set(h[mf].unit)))
p = a.copy(); p[ml] = l[ml]; p[mf] = f[mf]
write("v65s10final", p, "v64s10final", "v65s10final: v64 + gap L1538 x0.90 + forecast 11:22 x0.90; Saturday G61", h, a,
      "v64s10final", built_by="scripts/build_v65.py")
