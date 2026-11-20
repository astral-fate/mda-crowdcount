"""G77 (2026-11-20): does TabPFN-TS-3 as a 4th zero-shot member also help on the HEDGE forecast recipe (v28_23d:
gbm .15 / ft Chronos .09 / zero-shot .26 / TabPFN v2 .50)? G75 tested it on v22fm only (-0.0058, 6/8, FAIL).
PRE-REGISTERED (written before running): hedge-slot rule, not the adoption bar. Put add_tfu / add_tfc into pick 2
(v69hedge) only if it beats the v28_23d recipe on the 8-fold mean AND in >= 5/8 folds AND on the Sat19 fold.
Otherwise the hedge forecast stays v28_23d. Pick 1 is not touched either way.
  PYTHONPATH=.lib_tfts python experiments/exp_tabpfnts_hedge.py"""
import numpy as np
import pandas as pd
import exp_tabpfnts_fc as E

b = pd.read_pickle(E.C / "bank_v2.pkl")
b = b[(b.kind == "forecast") & b["copy"].isin(E.FOLDS)].dropna(subset=["y", "ref"]).copy()
b["now"] = b.now.astype(int); b["h"] = b.h.astype(int)
for v in E.NEW:
    b = b.merge(E.G72.long([E.C / f"fm_{v}.pkl", E.C / f"fm_{v}_replica.pkl"], v), on=["copy", "now", "cam", "h"], how="left")
    b[v] = b[v].fillna(b.timesfm)
base = lambda zs: 0.15 * b.gbm + 0.09 * b.chronos + 0.26 * zs + 0.50 * b.tabpfn_v2  # noqa: E731
Z = ["chronos_zs", "timesfm", "moirai"]
V = {"v28_23d": base(b[Z].mean(1)), **{f"add_{v}": base(b[Z + [v]].mean(1)) for v in E.NEW}}
R = pd.DataFrame([{"fold": c, **{k: float(np.abs(x[g.index] - g.y).sum() / np.abs(g.ref - g.y).sum()) for k, x in V.items()}}
                  for c, g in b.groupby("copy")]).set_index("fold").loc[E.FOLDS]
print(R.round(4).to_string()); print(R.mean().round(4).to_string())
for k in list(V)[1:]:
    d, w, sat = R[k].mean() - R.v28_23d.mean(), int((R[k] < R.v28_23d).sum()), R[k].iloc[-1] < R.v28_23d.iloc[-1]
    print(f"G77 {k} vs v28_23d {d:+.4f}, {w}/8 folds, Sat19 better {bool(sat)} -> {'HEDGE-OK' if d < 0 and w >= 5 and sat else 'NO'}")
R.to_csv(E.ROOT / "logs" / "tabpfnts_hedge.csv")
