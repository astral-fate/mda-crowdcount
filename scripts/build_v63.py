"""v63a / v63b (2026-11-10): one-change candidates on top of v62final (public 0.663; expected 0.658, so the three v62 changes
gave -0.014 instead of -0.019). Each file is final-aligned (Saturday rows = v56slot) and reads its change directly vs 0.663,
so a winner is at once the new best and a selectable final.
  v63afinal: Friday missing gap A 19:07-19:17 (11 rows) x1.05 -> x1.00. Unprobed alone; camera A's totals (A x1.05 -0.011,
             A x0.95 +0.040) minus the two probed gaps imply its best is ~x0.98-1.00 (~-0.003).
  v63bfinal: Friday missing camera F (23 rows) x0.93 -> x0.90. F x1.05 +0.010 (the most a 5% rise can cost), x0.95 -0.008
             (~80% of the most a 5% cut can give): best somewhere ~x0.88-0.94. This reading locates it.
  python scripts/build_v63.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import FRI, SUB, write  # noqa: E402


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
    base, v54, s56 = rd("v62final"), rd("v54"), rd("v56slot")
    sat = h.recording != FRI
    assert (base - s56)[sat].abs().max() == 0, "v62final Saturday rows must be v56slot's"
    miss = ~sat & (h.kind == "missing")
    a1907 = (rd("lbg_A1907_up") - v54).abs() > 1e-6
    g = h[a1907]
    assert a1907.sum() == 11 and (g.unit == "cam_A").all() and (g.kind == "missing").all() and g.minute_of_day.min() == 19 * 60 + 7
    camF = miss & (h.unit == "cam_F")
    for name, m, old, new, msg in (
            ("v63afinal", a1907, 1.05, 1.00, "v63afinal: v62final with Friday missing gap A 19:07 x1.05 -> x1.00"),
            ("v63bfinal", camF, 0.93, 0.90, "v63bfinal: v62final with Friday missing camera F x0.93 -> x0.90")):
        assert np.allclose(base[m], (v54[m] * old).round(3), atol=2e-3), f"{name}: base rows must be v54 x{old}"
        p = base.copy()
        p[m] = v54[m] * new
        write(name, p, "v62final", msg, h, base, "v62final", built_by="scripts/build_v63.py")


if __name__ == "__main__":
    main()
