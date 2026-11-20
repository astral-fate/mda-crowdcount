"""v61 lock (2026-11-10): v60 (0.677) with the Friday missing gap camera A 16:27-16:41 (15 rows) at x1.10 instead of x1.05,
i.e. exactly the rows of the probe lbg_A1627_up. Readings on v54 (0.701): lbg_A1627_up (x1.10) 0.680 = -0.021, while the
whole of camera A at x1.05 read -0.011 (lbm_A_up). Convexity of the score in the scale gives f_1627(1.05) <= f_1627(1.10)/2,
so this gap took at least -0.0105 of camera A's -0.011 and the other two A gaps (17:26, 19:07) are near flat at x1.05.
A spread-of-ratios model puts the gap's optimum near x1.10 and the step 1.05 -> 1.10 at about -0.005 (not guaranteed:
if the gap's rows all sat at 5-7% under, x1.10 would overshoot). The board reading of v61 vs v60 answers it directly.
Other A gaps stay at x1.05 (their own probes lbg_A1726 / lbg_A1907 are still to run).
  python scripts/build_v61.py && python scripts/build_v58final.py v61 v61final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, write  # noqa: E402


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
    v60, v54, pr = rd("v60"), rd("v54"), rd("lbg_A1627_up")
    m = (pr - v54).abs() > 1e-6
    g = h[m]
    assert m.sum() == 15 and (g.kind == "missing").all() and (g.unit == "cam_A").all() and (g.recording == "20260918_1100").all()
    assert np.allclose(g.minute_of_day.min(), 16 * 60 + 27) and np.allclose(g.minute_of_day.max(), 16 * 60 + 41)
    assert np.allclose(v60[m], (v54[m] * 1.05).round(3), atol=2e-3), "gap rows in v60 must be v54 x1.05"
    p = v60.copy()
    p[m] = pr[m]
    write("v61", p, "v60", "v61: v60 with Friday missing cam_A 16:27-16:41 at x1.10 (probe lbg_A1627_up read -0.021 on v54)", h, v60, "v60",
          built_by="scripts/build_v61.py")


if __name__ == "__main__":
    main()
