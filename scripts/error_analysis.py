"""Error analysis on the validation bank (scripts/bank.py): where the remaining error sits, per hole kind.

For each kind and slice: share of the reference error (how much of the score the slice can move), ratio of each
model and of the production blends (v10, v13), and signed bias (median log error). Writes docs/error_analysis.md.
  python scripts/error_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
MODELS = {"forecast": ["gbm", "chronos", "tabpfn_v2", "tabpfn_latest"],
          "hidden": ["gbm", "gbm_mask", "tabpfn_v2", "tabpfn_latest"],
          "hidden-future": ["gbm", "gbm_mask", "tabpfn_v2", "tabpfn_latest"],
          "missing": ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms"]}
BLENDS = {"forecast": {"v10": {"gbm": .1, "chronos": .5, "tabpfn_v2": .4}},
          "hidden": {"v10": {"tabpfn_v2": .5, "tabpfn_latest": .5}, "v13": {"tabpfn_latest": .8, "tabpfn_v2": .1, "gbm_mask": .1}},
          "hidden-future": {"v10": {"gbm": 1 / 3, "tabpfn_v2": 1 / 3, "tabpfn_latest": 1 / 3},
                            "v13": {"gbm_mask": .9, "tabpfn_latest": .1}},
          "missing": {"v10": {"gbm": .6, "tabpfn_v2": .2, "tabpfn_latest": .2},
                      "v13": {"gbm": .55, "tabpfn_v2": .1, "tabpfn_latest": .15, "chronos_ms": .2}}}


def add_blends(b):
    for kind, bl in BLENDS.items():
        m = b.kind == kind
        for name, w in bl.items():
            b.loc[m, name] = sum(wi * b.loc[m, c] for c, wi in w.items())
    return b


def slices(g, kind):
    s = {"day": g.day, "camera group": g.cam_grp, "level (ref quartile)": pd.qcut(g.ref, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]),
         "minutes since prayer": pd.cut(g.pr_since, [-1, 15, 45, 90, 1e4], labels=["0-15", "15-45", "45-90", ">90"]),
         "minutes until prayer": pd.cut(g.pr_until, [-1, 15, 45, 90, 1e4], labels=["0-15", "15-45", "45-90", ">90"])}
    if kind in ("forecast", "hidden-future"):
        s["horizon"] = pd.cut(g.h, [0, 3, 7, 11, 15], labels=["1-3", "4-7", "8-11", "12-15"])
    if kind in ("hidden", "hidden-future"):
        s["camera"] = g.cam
    if kind == "missing":
        s["gap length"] = pd.cut(g.glen, [0, 7, 10, 14, 25], labels=["<=7", "8-10", "11-14", "15+"])
        edge = np.minimum(g.pos, g.glen - 1 - g.pos)
        s["distance to gap edge"] = pd.cut(edge, [-1, 0, 2, 5, 30], labels=["0", "1-2", "3-5", "6+"])
    return s


def table(g, kind, cols):
    tot = g.refabs.sum()
    rows = []
    for sname, key in slices(g, kind).items():
        for lvl, gg in g.groupby(key, observed=True):
            r = {"slice": f"{sname}: {lvl}", "n": len(gg), "share of ref error": gg.refabs.sum() / tot}
            for c in cols:
                r[c] = np.abs(gg[c] - gg.y).sum() / gg.refabs.sum()
            best = cols[int(np.argmin([r[c] for c in cols]))]
            r["best"] = best
            r["bias of best (median log err)"] = float(np.median(np.log1p(gg[best].clip(lower=0)) - np.log1p(gg.y)))
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    b = add_blends(pd.read_pickle(CACHE / "bank.pkl"))
    md = ["# Error analysis (validation bank: 2 test-day folds + 2 replica days)\n",
          "Ratio = MAE / reference MAE inside the slice (lower is better). *share* = slice's part of the reference error, "
          "i.e. how much of the kind's score it can move.\n"]
    for kind, cols in MODELS.items():
        g = b[(b.kind == kind)].dropna(subset=cols)
        if kind in ("hidden", "hidden-future"):
            g = g[g.cam.isin(["cam_B", "cam_G", "cam_D"])]  # the cameras hidden in the real test
        allc = cols + [c for c in BLENDS[kind] if c in g.columns]
        t = table(g, kind, allc)
        head = {c: round(float(np.abs(g[c] - g.y).sum() / g.refabs.sum()), 4) for c in allc}
        print(f"\n=== {kind} (n={len(g)}) overall {head}")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(t.round(3).to_string(index=False))
        md += [f"\n## {kind} (n={len(g)})\n", "overall: " + ", ".join(f"{k} {v}" for k, v in head.items()) + "\n",
               t.round(3).to_markdown(index=False), "\n"]
    (ROOT / "docs" / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("\nwrote docs/error_analysis.md")


if __name__ == "__main__":
    main()
