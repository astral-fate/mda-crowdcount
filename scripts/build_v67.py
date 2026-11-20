"""v67s10final = v66s10final (0.628) with two steps pushed further (readings on v54 0.701):
  forecast origin 15:55: x0.90 -> x0.80 (x0.90 0.693, x0.80 0.690; rows of lbf_1555_x80)
  missing gap K 16:36:   x1.10 -> x1.20 (x1.10 0.694, x1.20 0.691; rows of lbg_K1636_x120)
Rejected: fc14:03 x0.80 0.704 (keep x0.90), camera D missing x1.10 0.702 / x0.90 0.703 (leave).
Friday only; Saturday = G61. Expected ~0.622.   python scripts/build_v67.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, FRI, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
a, v54 = rd("v66s10final"), rd("v54")
f80, f90, k120, k110 = rd("lbf_1555_x80"), rd("lbf_1555_dn"), rd("lbg_K1636_x120"), rd("lbg_K1636_up")
mf, mk = (f80 - v54).abs() > 1e-3, (k120 - v54).abs() > 1e-3
assert not (mf & mk).any() and set(h[mk].unit) == {"cam_K"}
assert ((a[mf] - f90[mf]).abs() < 2e-3).all(), "v66 15:55 rows must be the x0.90 rows"
assert ((a[mk] - k110[mk]).abs() < 2e-3).all(), "v66 K gap rows must be the x1.10 rows"
print("rows: 15:55", int(mf.sum()), "K gap", int(mk.sum()))
p = a.copy(); p[mf] = f80[mf]; p[mk] = k120[mk]
write("v67s10final", p, "v66s10final", "v67s10final: v66 + forecast 15:55 x0.80 + gap K1636 x1.20; Saturday G61", h, a,
      "v66s10final", built_by="scripts/build_v67.py")
