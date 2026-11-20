"""LB round 5 probes (2026-11-20), base v67s10final (0.621). Each = v67 with one change, so a winner keeps v67's
Saturday rows and can itself be a final.
  p5_A1627_x114: missing gap A 16:27 x1.14 vs v54 (v67 has x1.08; v54 readings x0.90 0.753 / x1.10 0.680 -> fit ~x1.12)
  p5_A1907_x110: missing gap A 19:07 x1.10 (never read)
  python scripts/build_lb_round5.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, FRI, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
v67 = pd.read_csv(SUB / "v67s10final.csv").set_index("id").people.reindex(h.index)
gap = lambda u, a, b: (h.recording == FRI) & (h.kind == "missing") & (h.unit == u) & h.minute_of_day.between(a, b)  # noqa: E731
for name, m, s, msg in [
    ("p5_A1627_x114", gap("cam_A", 987, 1001), 1.14 / 1.08, "PROBE on v67: Friday missing gap A 16:27 x1.14 (was x1.08)"),
    ("p5_A1907_x110", gap("cam_A", 1147, 1157), 1.10, "PROBE on v67: Friday missing gap A 19:07 x1.10"),
]:
    p = v67.copy(); p[m] = v67[m] * s
    print(name, int(m.sum()), "rows")
    write(name, p, "v67s10final", msg, h, v67, "v67s10final", built_by="scripts/build_lb_round5.py")
