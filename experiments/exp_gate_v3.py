"""Gate v3: simple robust experts + horizon bins for forecast / hidden-future / hidden, and a per-kind scale check.

The noise-aware missing gate gained because plain interpolation joined the experts. Same idea here:
  forecast experts  + last value (ref), mean of the last 3 / 5 / 10 released minutes (all at or before `now`)
  forecast bins     camera group x level (gate v2)  vs  x horizon (1-5 / 6-10 / 11-15)
  hidden-future     v19 fixed 1/3 mix vs LODO gates (global / horizon bins), with and without the reference
  hidden            v19 fixed .5/.5 vs LODO global / level-binned gates, with and without the reference
  scale             one multiplicative factor per kind fit on 3 days, applied to v19 on the 4th
Everything leave-one-day-out on the 4-day bank; adopt only if better pooled AND on >= 3 of 4 days.
  python experiments/exp_gate_v3.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("scripts", "src", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import compare_versions as CV  # noqa: E402

DAYS = CV.DAYS


def released():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    parts = [te[te.id.isna()]]
    for tag in ("A", "B"):
        t = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "test.csv")
        parts.append(t[t.id.isna()])
    rel = pd.concat(parts)
    return {r: g.pivot_table(index="minute_of_day", columns="unit", values="people") for r, g in rel.groupby("recording")}


def add_recent(g, W):
    """mean of the camera's released minutes in (now - k, now], k = 3 / 5 / 10 (falls back to the last value)."""
    for k in (3, 5, 10):
        out = np.full(len(g), np.nan)
        for (d, c, now), idx in g.groupby(["day", "cam", "now"]).groups.items():
            if c in W[d].columns:
                s = W[d][c].loc[now - k + 1:now].dropna()
                if len(s):
                    out[g.index.get_indexer(idx)] = s.mean()
        g[f"m{k}"] = np.where(np.isnan(out), g.ref.values, out)
    return g


def hbin(g):
    return pd.cut(g.h, [0, 5, 10, 15], labels=["h1-5", "h6-10", "h11-15"]).astype(str)


def score(g, p):
    err = np.abs(p - g.y.values)
    r = {"pooled": err.sum() / g.refabs.sum()}
    for d in DAYS:
        m = (g.day == d).values
        if m.any():
            r[d[4:8]] = err[m].sum() / g.refabs.values[m].sum()
    return r


def table(g, cands, base):
    res = {n: score(g, p) for n, p in cands.items()}
    b = res[base]
    for n, r in res.items():
        days = [k for k in r if k != "pooled"]
        r["days better"] = f"{sum(r[k] < b[k] - 1e-9 for k in days)}/{len(days)}"
    return pd.DataFrame(res).T


def scale_lodo(g, p):
    out = p.copy()
    for d in DAYS:
        te = (g.day == d).values
        if not te.any():
            continue
        grid = np.arange(0.90, 1.101, 0.01)
        e = [np.abs(s * p[~te] - g.y.values[~te]).sum() for s in grid]
        out[te] = p[te] * grid[int(np.argmin(e))]
    return out


if __name__ == "__main__":
    F = CV.frame()
    W = released()
    v19 = CV.VERSIONS["v19"][1]
    pd.set_option("display.width", 200)

    g = add_recent(F["forecast"].copy(), W)
    s0 = ["gbm", "chronos", "tabpfn_v2_mask", "tabpfn_latest"]
    lv, lvh = CV.lvl_bins, (lambda x: CV.lvl_bins(x) + "|" + hbin(x))
    c = {"v19 (gate v2)": CV.predict(g, v19["forecast"])}
    for extra in ([], ["ref"], ["m3"], ["m5"], ["m10"]):
        for bn, f in (("lvl", lv), ("lvl x h", lvh)):
            c[f"{bn} {'+'.join(['4 models'] + extra)}"] = CV.gate_lodo(g, s0 + extra, f, "global")
    c["v19 x scale"] = scale_lodo(g, c["v19 (gate v2)"])
    print("\n=== forecast (leave-one-day-out)\n", table(g, c, "v19 (gate v2)").round(4).to_string())

    g = F["hidden-future"]
    s0 = ["gbm", "gbm_mask", "tabpfn_v2", "tabpfn_latest"]
    one = lambda x: pd.Series("all", index=x.index)
    c = {"v19 (1/3 fixed)": CV.predict(g, v19["hidden-future"])}
    for extra in ([], ["ref"]):
        for bn, f in (("global", one), ("h", hbin), ("grp x h", lambda x: x.cam_grp + "|" + hbin(x))):
            c[f"{bn} {'+'.join(['4 models'] + extra)}"] = CV.gate_lodo(g, s0 + extra, f, "global")
    c["v19 x scale"] = scale_lodo(g, c["v19 (1/3 fixed)"])
    print("\n=== hidden-future\n", table(g, c, "v19 (1/3 fixed)").round(4).to_string())

    g = F["hidden"]
    s0 = ["gbm_mask", "tabpfn_v2", "tabpfn_latest"]
    lvl = lambda x: pd.cut(x.ref, [-1, 15, 40, 1e9], labels=["lo", "mid", "hi"]).astype(str)
    c = {"v19 (.5/.5 fixed)": CV.predict(g, v19["hidden"])}
    for extra in ([], ["ref"]):
        for bn, f in (("global", one), ("level", lvl)):
            c[f"{bn} {'+'.join(['3 models'] + extra)}"] = CV.gate_lodo(g, s0 + extra, f, "global")
    c["v19 x scale"] = scale_lodo(g, c["v19 (.5/.5 fixed)"])
    print("\n=== hidden\n", table(g, c, "v19 (.5/.5 fixed)").round(4).to_string())

    g = F["missing"]
    p = CV.predict(g, v19["missing"])
    print("\n=== missing\n", table(g, {"v19": p, "v19 x scale": scale_lodo(g, p)}, "v19").round(4).to_string())
