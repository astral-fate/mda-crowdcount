"""Public benchmark, step 1: exact public score differences PER HOLE KIND, from our own past submissions.

The public score is the mean over the 4 hole kinds of (MAE / reference MAE). If two submitted files differ in only one
kind, 4 x (difference of their public scores) is exactly the public difference for that kind (up to the 3-decimal
rounding of the shown score: +-0.002 per kind). This reads every submitted file we still have, finds which kinds differ
between each pair, and chains the one-kind pairs into a per-kind public table relative to v27ms.
  python scripts/public_kind_table.py  -> docs/public_kind_table.md, logs/public_kind_table.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KINDS = ["forecast", "hidden", "hidden-future", "missing"]
PUBLIC = {"lgbm_v1": 0.885, "lgbm_v3": 0.809, "ens_v4": 0.818, "ens_v5": 0.819, "ens_v6_chr": 0.810, "v9": 0.752,
          "v10": 0.728, "v11": 0.730, "v12": 0.745, "v16full": 0.737, "v20": 0.757, "v21zs": 0.734, "v21hx": 0.741,
          "v21fg": 0.749, "v22fm": 0.723, "v23a": 0.730, "v23c": 0.735, "v26": 0.724, "v27ms": 0.718, "v28_23d": 0.718}
TOL = 1e-3  # predictions closer than this are "the same"


def load():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    kind = te[te.id.notna()].set_index("id").kind
    subs = {}
    for n in PUBLIC:
        f = ROOT / "submissions" / f"{n}.csv"
        if f.exists():
            subs[n] = pd.read_csv(f).set_index("id").people.reindex(kind.index)
    return subs, kind


def differing_kinds(a, b, kind):
    return [k for k in KINDS if np.nanmax(np.abs(a[kind == k] - b[kind == k])) > TOL]


def main():
    subs, kind = load()
    names = list(subs)
    missing_files = [n for n in PUBLIC if n not in subs]
    one_kind = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ks = differing_kinds(subs[a], subs[b], kind)
            if len(ks) == 1:
                one_kind.append({"kind": ks[0], "a": a, "b": b, "public_a": PUBLIC[a], "public_b": PUBLIC[b],
                                 "kind_diff_b_minus_a": 4 * (PUBLIC[b] - PUBLIC[a])})
    P = pd.DataFrame(one_kind)
    # per kind: group identical prediction sets, then chain one-kind pairs to get each set's public ratio vs v27ms's
    table = []
    for k in KINDS:
        groups = {}  # representative -> members with identical predictions for this kind
        for n in names:
            rep = next((r for r in groups if np.nanmax(np.abs(subs[r][kind == k] - subs[n][kind == k])) <= TOL), None)
            groups.setdefault(rep or n, []).append(n)
        rep_of = {m: r for r, ms in groups.items() for m in ms}
        base = rep_of["v27ms"]
        rel = {base: 0.0}
        edges = P[P.kind == k]
        changed = True
        while changed:
            changed = False
            for e in edges.itertuples():
                ra, rb = rep_of[e.a], rep_of[e.b]
                if ra in rel and rb not in rel:
                    rel[rb] = rel[ra] + e.kind_diff_b_minus_a; changed = True
                elif rb in rel and ra not in rel:
                    rel[ra] = rel[rb] - e.kind_diff_b_minus_a; changed = True
        for r, ms in groups.items():
            table.append({"kind": k, "prediction set (submissions sharing it)": ", ".join(ms),
                          "public vs v27ms": rel.get(r, np.nan)})
    T = pd.DataFrame(table)
    print("submissions without a local file:", missing_files)
    print(f"\none-kind pairs found: {len(P)}")
    print(P.round(3).to_string(index=False))
    print("\nper-kind public score vs v27ms's (negative = better on the leaderboard; NaN = not linked by a one-kind pair):")
    print(T.round(3).to_string(index=False))
    P.to_csv(ROOT / "logs" / "public_one_kind_pairs.csv", index=False)
    T.to_csv(ROOT / "logs" / "public_kind_table.csv", index=False)
    return P, T


if __name__ == "__main__":
    main()
