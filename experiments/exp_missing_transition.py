"""G58: do missing-gap predictions miss at TRANSITION gaps (big level change across the gap)?
Motivation (2026-11-09 board): Friday camera A missing x1.05 = -0.011 public (x0.95 = +0.040), although the rehearsal
bank shows camera A unbiased (pred/truth 0.98-1.04, x1.05 worse on 4/4 days). 6 of the 18 real A/E/F gaps sit at
prayer-driven transitions (edges differ > 30%, e.g. Fri A 16:27-16:41 485 -> 315, Fri E 20:06-20:18 199 -> 332).
Test on the 4-day missing bank (production blend .4 gbm + .4 tabpfn_latest + .2 chronos_ms): split simulated gaps
into transition (|after - before| / mean > 0.30, edges = 5-min means of the true series) vs calm, and try pulling the
prediction toward the straight line between the edges (weight w). Pass bar: > 0.01 better on most days.
  python experiments/exp_missing_transition.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load, wide  # noqa: E402


def main():
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    b = pickle.load(open(ROOT / "data" / "cache" / "bank_missing_si.pkl", "rb"))
    b = b[b.kind == "missing"].copy()
    b["p"] = 0.4 * b.gbm + 0.4 * b.tabpfn_latest + 0.2 * b.chronos_ms
    p0 = int(b.pos.min())
    b["start"] = b.tod - (b.pos - p0)
    b["end"] = b.start + b.glen - 1
    edges = {}
    for key in b[["day", "cam", "start", "end"]].drop_duplicates().itertuples(index=False):
        s = W[key.day][key.cam]
        bef = s.reindex(range(int(key.start) - 5, int(key.start))).mean()
        aft = s.reindex(range(int(key.end) + 1, int(key.end) + 6)).mean()
        edges[tuple(key)] = (bef, aft)
    e = np.array([edges[(r.day, r.cam, r.start, r.end)] for r in b[["day", "cam", "start", "end"]].itertuples(index=False)])
    b["bef"], b["aft"] = e[:, 0], e[:, 1]
    b = b.dropna(subset=["bef", "aft"])
    frac = (b.pos - p0 + 1) / (b.glen + 1)
    b["interp"] = b.bef + frac * (b.aft - b.bef)
    b["jump"] = (b.aft - b.bef).abs() / ((b.aft + b.bef) / 2).clip(lower=1)
    b["trans"] = b.jump > 0.30
    print(f"bank missing rows {len(b)}; gaps {b.groupby(['day', 'cam', 'start']).ngroups}; "
          f"transition rows {int(b.trans.sum())} ({b.trans.mean():.0%})")
    rows = []
    for d, g in b.groupby("day"):
        den = np.abs(g.ref - g.y).sum()
        r = dict(day=d[4:8], trans_rows=int(g.trans.sum()),
                 pred_over_truth_trans=g[g.trans].p.sum() / g[g.trans].y.sum(),
                 interp_over_truth_trans=g[g.trans].interp.sum() / g[g.trans].y.sum())
        for w in (0.0, 0.25, 0.5, 1.0):
            for scope in ("trans", "all"):
                m = g.trans if scope == "trans" else np.ones(len(g), bool)
                q = np.where(m, g.p + w * (g.interp - g.p), g.p)
                r[f"{scope} w{w}"] = np.abs(q - g.y).sum() / den
        rows.append(r)
    R = pd.DataFrame(rows).set_index("day")
    print(R.round(3).to_string())
    for c in [c for c in R.columns if " w" in c and not c.endswith("w0.0")]:
        dl = R[c] - R["trans w0.0"]
        print(f"{c}: mean delta {dl.mean():+.4f}; better {int((dl < 0).sum())}/{len(R)}")
    t = b[b.trans]
    err_model = np.abs(t.p - t.y)
    err_interp = np.abs(t.interp - t.y)
    print(f"transition rows: |model err| {err_model.mean():.1f}, |interp err| {err_interp.mean():.1f}; "
          f"rising gaps pred/truth {t[t.aft > t.bef].p.sum() / t[t.aft > t.bef].y.sum():.3f}, "
          f"falling gaps {t[t.aft < t.bef].p.sum() / t[t.aft < t.bef].y.sum():.3f}")


if __name__ == "__main__":
    main()
