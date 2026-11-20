"""Leave-one-day-out check of the fine-tuned Chronos gap filler (chronos_ms_ft) on the missing rows of the bank."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import expert as X
import error_analysis as E

b = E.add_blends(pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl"))
m = b[b.kind == "missing"].copy()
td = pd.read_pickle(ROOT / "data" / "cache" / "imp_td.pkl")
m = m.merge(td, on=["day", "round", "cam", "tod"], how="left")
rep = {}
for tag, r in (("A", "20260911_1100"), ("B", "20260912_1100")):
    t = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "truth.csv")
    f = pd.read_csv(ROOT / "data" / "replica" / tag / "chronos_ms_ft.csv").merge(t[["id", "unit", "minute_of_day"]], on="id")
    for x in f.itertuples():
        rep[(r, x.unit, x.minute_of_day)] = x.chronos_ms_ft
ri = m.src == "replica"
m.loc[ri, "chronos_ms_ft"] = [rep.get((d, c, t), np.nan) for d, c, t in zip(m.day[ri], m.cam[ri], m.tod[ri])]
m["chronos_ms_ft"] = m.chronos_ms_ft.fillna(m.ref).clip(lower=0)
print("coverage", m.chronos_ms_ft.notna().mean())
R = lambda g, c: round(float(np.abs(g[c] - g.y).sum() / g.refabs.sum()), 4)
for c in ("ref", "chronos_ms", "chronos_ms_ft", "gbm", "v13"):
    print(f"{c:15s}", R(m, c), {d[4:8]: R(g, c) for d, g in m.groupby("day")}, "| I-M", R(m[m.cam_grp == "I-M"], c))
bb = pd.concat([b[b.kind != "missing"], m], ignore_index=True)
for cols in (["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms"], ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms_ft"],
             ["gbm", "tabpfn_latest", "chronos_ms", "chronos_ms_ft"]):
    X.MODELS["missing"] = cols
    r = X.lodo(bb, "missing", lams=(0.0,)).loc[["fixed", "v13"]]
    print(cols, "\n", r.to_string())
