"""v70hedge = FINAL PICK 2 candidate (replaces v69hedge), 2026-11-20.
= v69hedge with ONLY the 246 Saturday MISSING rows taken from v48ms: the missing blend's TabPFN member (.4) is the
equal mean of six TabPFN generations instead of 'latest' alone (rows built and control-checked on 2026-11-11 by
scripts/build_v48_generations.py; never used in a final because G45 missed the 0.01 bar).
Evidence (G45, logs/missing_generations.csv): gbm .5 + equal6 .5 vs gbm .5 + latest .5 = 0.7278 vs 0.7307, better in
6/8 rounds; on the Saturday fold 0.7120 vs 0.7182, better in 3/4 rounds.
Hedge rule (same as G77, pick 2 only): better on the mean, in most rounds, and on the Saturday fold -> OK.
Friday rows = v67s10final exactly (public must read 0.621). Everything else = v69hedge.
  python scripts/build_v70hedge.py"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, write  # noqa: E402
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
base, v47, v48, a = rd("v69hedge"), rd("v47"), rd("v48ms"), rd("v67s10final")
m = (h.recording == "20260919_1100") & (h.kind == "missing")
assert m.sum() == 246 and ((base[m] - v47[m]).abs() < 1e-9).all(), "Saturday missing rows must still be v47's"
assert v48[m].notna().all() and (v48[m] >= 0).all()
p = base.copy()
p[m] = v48[m]
assert ((p[~m] - base[~m]).abs() < 1e-9).all()
fri = h.recording != "20260919_1100"
assert ((p[fri] - a[fri]).abs() < 1e-9).all(), "Friday rows must equal v67s10final"
r = p[m] / base[m].clip(lower=1e-6)
print(f"Saturday missing rows replaced: {int(m.sum())}; mean |diff| {(p[m] - base[m]).abs().mean():.2f} people; "
      f"ratio p5/p95 {r.quantile(.05):.3f}/{r.quantile(.95):.3f}")
write("v70hedge", p, "v69hedge", "v70hedge: v69hedge + Saturday missing TabPFN member = six-generation mean (G45)", h,
      base, "v69hedge", built_by="scripts/build_v70hedge.py")
