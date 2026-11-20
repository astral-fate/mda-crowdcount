"""v64s10final = v63as10final (0.652) + camera F x0.90 rows of v63bs10final (0.662, -0.001) + gap K 16:36 x1.10 rows of
lbg_K1636_up (0.694 vs v54 0.701, -0.007). Disjoint rows, Saturday = G61 rows. Expected ~0.644.
  python scripts/build_v64.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, FRI, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
a, b, k, v54 = rd("v63as10final"), rd("v63bs10final"), rd("lbg_K1636_up"), rd("v54")
mb, mk = ((b - a).abs() > 1e-3) & (h.unit == "cam_F"), (k - v54).abs() > 1e-3
assert mb.sum() > 0 and set(h[mk].unit) == {"cam_K"} and not (mb & mk).any()
assert ((a[mk] - v54[mk]).abs() < 1e-3).all(), "K rows of the base differ from v54"
p = a.copy(); p[mb] = b[mb]; p[mk] = k[mk]
write("v64s10final", p, "v63as10final", "v64s10final: v63a + F x0.90 + gap K1636 x1.10; Saturday G61", h, a, "v63as10final",
      built_by="scripts/build_v64.py")
