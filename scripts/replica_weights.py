"""Per-kind blend weights on the replica (grid over the simplex, step 0.1), reporting pooled and per-replica
ratios so a choice can be checked for stability across both days.
  python scripts/replica_weights.py r11 [--extra chronos_ms]"""
import itertools, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_replica as S

KCOLS = {"forecast": ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos"], "hidden": ["gbm", "tabpfn_v2", "tabpfn_latest"],
         "hidden-future": ["gbm", "tabpfn_v2", "tabpfn_latest"], "missing": ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms"]}


def ratio(g, p):
    return float(np.abs(p - g.truth).sum() / np.abs(g.ref - g.truth).sum())


def grid(T, kind, cols, top=5):
    g = T[(T.kind == kind) & T.ref.notna()]
    cols = [c for c in cols if c in g.columns and g[c].notna().all()]
    res = []
    steps = np.round(np.arange(0, 1.01, 0.1), 2)
    for w in itertools.product(steps, repeat=len(cols)):
        if abs(sum(w) - 1) > 1e-6:
            continue
        p = sum(wi * g[c] for wi, c in zip(w, cols))
        res.append((ratio(g, p), dict(zip(cols, w)), {t: round(ratio(gg, sum(wi * gg[c] for wi, c in zip(w, cols))), 4)
                                                     for t, gg in g.groupby("tag")}))
    res.sort(key=lambda x: x[0])
    print(f"{kind}: current blend {ratio(g, g.pred):.4f}")
    for r, w, per in res[:top]:
        print(f"   {r:.4f} {per} {{{', '.join(f'{k}: {v}' for k, v in w.items() if v)}}}")
    return res[0]


if __name__ == "__main__":
    name = sys.argv[1]
    extra = [("chronos_ms", "chronos_ms.csv", "chronos_ms")] if "--extra" in sys.argv else []
    T = S.frame(name, extra=extra)
    best = {k: grid(T, k, c) for k, c in KCOLS.items()}
    print("best-weights score:", round(np.mean([b[0] for b in best.values()]), 4))
