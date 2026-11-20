"""v66s10final = v65s10final (0.638) + forecast origin 14:03 x0.90 rows of lbf_1403_dn (0.699 vs v54 0.701, -0.002)
+ forecast origin 15:55 x0.90 rows of lbf_1555_dn (0.693, -0.008; x1.10 was +0.011). Disjoint Friday rows; Saturday = G61.
Expected ~0.628.   python scripts/build_v66.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, FRI, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
a, f1, f2, v54 = rd("v65s10final"), rd("lbf_1403_dn"), rd("lbf_1555_dn"), rd("v54")
m1, m2 = (f1 - v54).abs() > 1e-3, (f2 - v54).abs() > 1e-3
assert m1.sum() > 0 and m2.sum() > 0 and not (m1 & m2).any()
for m, n in ((m1, "fc1403"), (m2, "fc1555")):
    assert ((a[m] - v54[m]).abs() < 1e-3).all(), f"{n} rows of the base differ from v54"
print("rows: 14:03", int(m1.sum()), sorted(set(h[m1].unit)), "15:55", int(m2.sum()), sorted(set(h[m2].unit)))
p = a.copy(); p[m1] = f1[m1]; p[m2] = f2[m2]
write("v66s10final", p, "v65s10final", "v66s10final: v65 + forecast 14:03 x0.90 + forecast 15:55 x0.90; Saturday G61", h, a,
      "v65s10final", built_by="scripts/build_v66.py")
