"""G42: CPU-only checks on the validation bank (data/cache/bank_v2.pkl), each a FIXED rule chosen before scoring
(forecast-combination literature: equal weights over diverse members; shrink toward the reference on hard kinds).
Production recipes (v27ms / v36shr):
  hidden         tabpfn_v2 .5 / tabpfn_latest .5
  hidden-future  gbm .334 / tabpfn_v2 .333 / tabpfn_latest .333
  missing        gbm .4 / tabpfn_latest .4 / chronos_ms_ft .2
Candidates (pre-registered):
  hidden   +gbm equal thirds; +gbm +chronos_hidden equal quarters; shrink .1/.2 toward ref
  hf       shrink .1/.2 toward ref (Friday public already uses .2)
  missing  equal thirds; shrink .1/.2 toward the linear-interpolation reference; + chronos_ms equal quarters
Score per kind = sum|err| / sum|ref err| per copy, averaged per source day, then over source days (bank convention).
Bar: > 0.01 better on the kind AND better on most source days.
  python experiments/exp_fixed_members.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def kind_score(g, p):
    d = pd.DataFrame({"src": g.src_day.values, "copy": g["copy"].values, "e": np.abs(p - g.y.values),
                      "r": np.abs(g.ref.values - g.y.values)})
    k = d.groupby(["src", "copy"])[["e", "r"]].sum()
    per_src = (k.e / k.r).groupby(level="src").mean()
    return float(per_src.mean()), per_src


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[b.y.notna() & b.ref.notna()]
    out = []
    specs = {
        "hidden": {"prod": {"tabpfn_v2": .5, "tabpfn_latest": .5},
                   "+gbm thirds": {"tabpfn_v2": 1, "tabpfn_latest": 1, "gbm": 1},
                   "+gbm+chronos_hidden quarters": {"tabpfn_v2": 1, "tabpfn_latest": 1, "gbm": 1, "chronos_hidden": 1}},
        "hidden-future": {"prod": {"gbm": .334, "tabpfn_v2": .333, "tabpfn_latest": .333}},
        "missing": {"prod": {"gbm": .4, "tabpfn_latest": .4, "chronos_ms_ft": .2},
                    "equal thirds": {"gbm": 1, "tabpfn_latest": 1, "chronos_ms_ft": 1},
                    "+chronos_ms quarters": {"gbm": 1, "tabpfn_latest": 1, "chronos_ms_ft": 1, "chronos_ms": 1}},
    }
    for kind, recs in specs.items():
        g = b[b.kind == kind]
        need = sorted({c for r in recs.values() for c in r})
        g = g.dropna(subset=need)
        base = None
        for name, w in recs.items():
            p = sum(g[c].values * v for c, v in w.items()) / sum(w.values())
            variants = {name: p}
            if name == "prod":
                for a in (0.1, 0.2):
                    variants[f"prod shrink {a}"] = (1 - a) * p + a * g.ref.values
            for vn, vp in variants.items():
                s, per = kind_score(g, vp)
                if vn == "prod":
                    base = per
                out.append(dict(kind=kind, variant=vn, score=round(s, 4), rows=len(g),
                                better_days=int((per < base).sum()), days=len(per),
                                per_day=per.round(3).to_dict()))
    R = pd.DataFrame(out)
    R.to_csv(ROOT / "logs" / "fixed_members.csv", index=False)
    for kind, g in R.groupby("kind", sort=False):
        print(f"\n{kind} ({g.rows.iloc[0]} rows)")
        b0 = g[g.variant == "prod"].score.iloc[0]
        for x in g.itertuples():
            flag = "PASS" if (b0 - x.score > 0.01 and x.better_days > x.days / 2) else ""
            print(f"  {x.variant:32s} {x.score:.4f}  ({x.score - b0:+.4f})  better on {x.better_days}/{x.days} source days {flag}")
            print(f"      per source day {x.per_day}")


if __name__ == "__main__":
    main()
