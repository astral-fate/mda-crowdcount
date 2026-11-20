"""v68hedge = FINAL PICK 2 candidate (replaces v36shr as the hedge), 2026-11-20.
= v67s10final with ONLY the Saturday forecast rows taken from v28_23d (forecast recipe gbm .15 / ft Chronos .09 /
zero-shot .26 / TabPFN v2 .50 instead of v22fm's .10 / .125 / .375 / .40).
Why: Kaggle keeps the BETTER of the two selected finals, so pick 2 should be a different bet with the same expected
score. v36shr's Saturday forecast + missing rows are IDENTICAL to v67's (it only differs on camera D, where v67's
choices were validated better), so it almost never beats pick 1. v28_23d tied v22fm on Friday's REAL forecast holes
(0.716 vs 0.716) and is better on every offline fold (mean -0.05, 8/8; offline is known to favour TabPFN-heavy mixes),
so its expected Saturday score is ~equal while its rows differ (ratio p5-p95 0.94-1.04).
Friday rows = v67 exactly (public score must equal v67's). Saturday hidden / hf / missing = v67.
  python scripts/build_v68hedge.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
a, fm, d = rd("v67s10final"), rd("v22fm"), rd("v28_23d")
m = (h.recording == "20260919_1100") & (h.kind == "forecast")
assert ((a[m] - fm[m]).abs() < 2e-3).all(), "v67 Saturday forecast rows must be v22fm's"
assert d[m].notna().all() and (d[m] >= 0).all()
p = a.copy()
p[m] = d[m]
assert ((p[~m] - a[~m]).abs() < 1e-9).all()
print("Saturday forecast rows replaced:", int(m.sum()))
write("v68hedge", p, "v67s10final", "v68hedge: v67 + Saturday forecast = v28_23d recipe (final pick 2 hedge)", h, a,
      "v67s10final", built_by="scripts/build_v68hedge.py")
