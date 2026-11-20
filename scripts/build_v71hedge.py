"""v71hedge = FINAL PICK 2 candidate (replaces v70hedge), 2026-11-20.
= v70hedge with ONLY the 1,430 Saturday forecast rows changed: the second TabPFN-TS-3 variant (tfc = own history +
prayer clock as known covariates) joins the zero-shot slot as a 5th member (slot = Chronos-2 zs, TimesFM-2.5, Moirai-2,
tfu, tfc; slot weight .2625 of the v28_23d recipe).
Evidence (G78b, experiments/exp_hedge_extras.py): 0.5690 vs 0.5706 for the v70hedge recipe, better in 6/8 folds and on
the Sat19 fold -> meets the pick-2 hedge rule (far below the 0.01 adoption bar; pick 1 untouched).
Applied as a delta: row += .2625 * (mean5 - mean4). Friday rows = v67s10final exactly (public must read 0.621).
  python scripts/build_v71hedge.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v60 import SUB, write  # noqa: E402
from build_fm_subs import C, CH, paths  # noqa: E402
SAT = "20260919_1100"
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
base, a = rd("v70hedge"), rd("v67s10final")
one = lambda f, use="zero": paths("test", [("m", f, use)])  # noqa: E731
M4 = [one(CH), one([C / "fm_timesfm.pkl"]), one([C / "fm_moirai.pkl"]), one([C / "fm_tfu.pkl"])]
TC = one([C / "fm_tfc.pkl"])
m = (h.recording == SAT) & (h.kind == "forecast")
dl = []
for x in h[m].itertuples():
    k, j = (x.recording, int(x.now_minute_of_day), x.unit), int(x.minute_of_day) - int(x.now_minute_of_day) - 1
    m4 = np.mean([z[k][j] for z in M4])
    dl.append(0.2625 * ((4 * m4 + TC[k][j]) / 5 - m4))
dl = np.asarray(dl)
assert m.sum() == 1430 and np.isfinite(dl).all()
p = base.copy()
p[m] = (base[m] + dl).clip(lower=0)
assert ((p[~m] - base[~m]).abs() < 1e-9).all()
fri = h.recording != SAT
assert ((p[fri] - a[fri]).abs() < 1e-9).all(), "Friday rows must equal v67s10final"
print(f"Saturday forecast rows {int(m.sum())}: mean |delta| {np.abs(dl).mean():.3f} people, "
      f"ratio p5/p95 {np.percentile(p[m] / base[m].clip(lower=1e-6), [5, 95]).round(3)}")
write("v71hedge", p, "v70hedge", "v71hedge: v70hedge + Saturday forecast 5th zero-shot member TabPFN-TS-3 tfc (G78b)", h,
      base, "v70hedge", built_by="scripts/build_v71hedge.py")
