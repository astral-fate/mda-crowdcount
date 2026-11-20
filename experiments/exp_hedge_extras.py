"""G78 (2026-11-20): two free add-ons for PICK 2 (v70hedge), from predictions already on disk. No GPU.
 (a) camera D hidden: pool_plain (plain TabPFN v2 on a random 10k pooled context, G68 by-product) as an 8th member
     next to combo7 (six generations + neighbour columns, + pooled fine-tuned TabPFN v2).
 (b) forecast: BOTH TabPFN-TS-3 variants (tfu own history, tfc + prayer clock) as 4th and 5th zero-shot members on the
     v28_23d weights, vs the current pick-2 recipe (tfu only).
PRE-REGISTERED hedge rule (pick 2 only; written before running), measured against the CURRENT pick-2 recipe:
 (a) combo8 better than combo7 on the 4-cell mean AND in >= 3/4 cells.
 (b) add both better than add_tfu on the 8-fold mean AND in >= 5/8 folds AND on the Sat19 fold.
  PYTHONPATH=".lib_tfts;experiments" python experiments/exp_hedge_extras.py"""
import pickle
import numpy as np
import pandas as pd
import exp_tabpfnts_fc as E
from exp_combo_D import PAY, PRED, GENS, ROOT

P, pay = pickle.loads(PRED.read_bytes()), pickle.loads(PAY.read_bytes())
ft = pickle.loads((ROOT / "data" / "cache" / "ft_pooled_D_pred.pkl").read_bytes())
ex = lambda a: np.clip(np.expm1(a), 0, None)  # noqa: E731
rows = []
for n, d in pay.items():
    den = np.abs(d["ref"] - d["ytrue"]).sum()
    sc = lambda p: float(np.abs(p - d["ytrue"]).sum() / den)  # noqa: E731
    ne6 = np.c_[[ex(P[n][g]) for g in GENS]].T
    f, pp = ex(ft[n]["ft_pool"]), ex(ft[n]["pool_plain"])
    rows.append(dict(cell=n, combo7=sc(np.c_[ne6, f].mean(1)), combo8=sc(np.c_[ne6, f, pp].mean(1)),
                     ft_x2=sc(np.c_[ne6, f, f].mean(1)), pool_plain=sc(pp)))
R = pd.DataFrame(rows).set_index("cell")
print(R.round(4).to_string()); print(R.mean().round(4).to_string())
d, w = R.combo8.mean() - R.combo7.mean(), int((R.combo8 < R.combo7).sum())
print(f"G78a combo8 vs combo7 {d:+.4f}, {w}/4 -> {'HEDGE-OK' if d < 0 and w >= 3 else 'NO'}\n")

b = pd.read_pickle(E.C / "bank_v2.pkl")
b = b[(b.kind == "forecast") & b["copy"].isin(E.FOLDS)].dropna(subset=["y", "ref"]).copy()
b["now"] = b.now.astype(int); b["h"] = b.h.astype(int)
for v in E.NEW:
    b = b.merge(E.G72.long([E.C / f"fm_{v}.pkl", E.C / f"fm_{v}_replica.pkl"], v), on=["copy", "now", "cam", "h"], how="left")
    b[v] = b[v].fillna(b.timesfm)
base = lambda zs: 0.15 * b.gbm + 0.09 * b.chronos + 0.26 * zs + 0.50 * b.tabpfn_v2  # noqa: E731
Z = ["chronos_zs", "timesfm", "moirai"]
V = {"add_tfu": base(b[Z + ["tfu"]].mean(1)), "add_both": base(b[Z + ["tfu", "tfc"]].mean(1))}
F = pd.DataFrame([{"fold": c, **{k: float(np.abs(x[g.index] - g.y).sum() / np.abs(g.ref - g.y).sum()) for k, x in V.items()}}
                  for c, g in b.groupby("copy")]).set_index("fold").loc[E.FOLDS]
print(F.round(4).to_string()); print(F.mean().round(4).to_string())
d, w, s = F.add_both.mean() - F.add_tfu.mean(), int((F.add_both < F.add_tfu).sum()), F.add_both.iloc[-1] < F.add_tfu.iloc[-1]
print(f"G78b add_both vs add_tfu {d:+.4f}, {w}/8, Sat19 better {bool(s)} -> {'HEDGE-OK' if d < 0 and w >= 5 and s else 'NO'}")
