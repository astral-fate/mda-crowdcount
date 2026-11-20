"""Score a replica run with the competition metric: per hole kind, MAE / MAE of the host reference; the score is
the mean over the four kinds (lower is better). References follow the competition page:
  forecast       last released value of that camera, at most 5 minutes before now
  hidden         best single visible camera, scaled (camera and scale chosen on the training days)
  hidden-future  that hidden reference's value at now
  missing        linear interpolation across the gap (nearest released values on both sides)

  python scripts/score_replica.py v11            # scores submissions of v11@A and v11@B, pooled and per replica
  python scripts/score_replica.py v11 --cols     # also scores each model column (gbm, chronos, tabpfn_*) alone
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "data" / "replica"
sys.path.insert(0, str(ROOT / "scripts"))
KINDS = ["forecast", "hidden", "hidden-future", "missing"]


def references(tag):
    raw = REP / tag / "raw"
    te, tr = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "train.csv")
    rec = pd.read_csv(raw / "recordings.csv")
    T = pd.read_csv(raw / "truth.csv")
    R = T.recording.iloc[0]
    W = te[te.id.isna()].pivot_table(index="minute_of_day", columns="unit", values="people")
    W = W.reindex(range(int(te.minute_of_day.min()), int(te.minute_of_day.max()) + 1))
    trw = {r: g.pivot_table(index="minute_of_day", columns="unit", values="people")
           for r, g in tr[tr.recording.isin(rec[rec.split == "train"].recording)].groupby("recording")}
    ref = pd.Series(np.nan, index=T.id)
    for x in T[T.kind == "forecast"].itertuples():
        s = W[x.unit].loc[x.now_minute_of_day - 5:x.now_minute_of_day].dropna()
        ref[x.id] = s.iloc[-1] if len(s) else np.nan
    for c, g in T[T.kind == "missing"].groupby("unit"):
        a = W[c]
        for x in g.itertuples():
            lo, hi = a.loc[:x.minute_of_day - 1].dropna(), a.loc[x.minute_of_day + 1:].dropna()
            if len(lo) and len(hi):
                t0, t1 = lo.index[-1], hi.index[0]
                ref[x.id] = lo.iloc[-1] + (x.minute_of_day - t0) / (t1 - t0) * (hi.iloc[0] - lo.iloc[-1])
            else:
                ref[x.id] = (lo.iloc[-1] if len(lo) else hi.iloc[0])
    for tgt in T[T.kind == "hidden"].unit.unique():
        best = (np.inf, None, 1.0)
        for v in [c for c in W.columns if W[c].notna().mean() > 0.3]:
            ys, xs = [], []
            for w in trw.values():
                if tgt in w.columns and v in w.columns:
                    ok = w[tgt].notna() & w[v].notna()
                    ys.append(w[tgt][ok].values); xs.append(w[v][ok].values)
            if not ys or sum(map(len, ys)) < 50:
                continue
            y, xv = np.concatenate(ys), np.concatenate(xs)
            k = np.median(y) / max(np.median(xv), 1e-6)
            e = np.mean(np.abs(k * xv - y))
            if e < best[0]:
                best = (e, v, k)
        _, rc, k = best
        for x in T[(T.unit == tgt) & (T.kind == "hidden")].itertuples():
            ref[x.id] = k * W[rc].get(x.minute_of_day, np.nan)
        for x in T[(T.unit == tgt) & (T.kind == "hidden-future")].itertuples():
            ref[x.id] = k * W[rc].get(int(x.now_minute_of_day), np.nan)
    return T.assign(ref=T.id.map(ref))


def score(T, pred, allow_partial=False):
    """pred: a column name of T (rows may share ids across copies), or a Series indexed by id (one copy).
    Cohort = rows with truth and reference. A missing prediction there raises unless allow_partial (single-model
    diagnostics), in which case the per-kind coverage is returned and the score is NOT comparable across models."""
    T = T.assign(p=T[pred].values if isinstance(pred, str) else T.id.map(pred))
    out, cov = {}, {}
    for k in KINDS:
        g = T[(T.kind == k) & T.ref.notna() & T.truth.notna()]
        ok = g.p.notna()
        cov[k] = float(ok.mean()) if len(g) else float("nan")
        if not ok.all() and not allow_partial:
            raise ValueError(f"missing predictions on {int((~ok).sum())} {k} rows: refusing to score a partial candidate")
        g = g[ok]
        out[k] = np.abs(g.p - g.truth).sum() / np.abs(g.ref - g.truth).sum() if len(g) else float("nan")
    out["score"] = float(np.mean([out[k] for k in KINDS]))
    out["coverage"] = cov
    return out


def fmt(name, s):
    return f"{name:22s} score {s['score']:.4f} | " + " ".join(f"{k} {s[k]:.4f}" for k in KINDS)


_REF = {}


def frame(name, extra=()):
    """pooled replica frame: truth, reference, the run's submission (pred) and every model column of the run;
    `extra` = (label, csv name inside data/replica/<tag>/, column) for side predictions such as chronos_ms.csv."""
    from replica_layouts import LAYOUTS
    Ts = []
    for tag in [l.tag for l in LAYOUTS]:
        sub = REP / tag / "submissions" / f"{name}@{tag}.csv"
        if not sub.exists():
            continue
        if tag not in _REF:
            _REF[tag] = references(tag)
        T = _REF[tag].copy()
        T["tag"] = tag
        T["pred"] = T.id.map(pd.read_csv(sub).set_index("id").people)
        pdir = ROOT / "data" / "preds" / f"{name}@{tag}"
        for f in ("gbm.csv", "tabpfn.csv", "chronos.csv"):
            if (pdir / f).exists():
                d = pd.read_csv(pdir / f).set_index("id")
                for c in [c for c in d.columns if c in ("gbm", "chronos") or c.startswith("tabpfn_")]:
                    T[c] = T.id.map(d[c])
        for label, fname, col in extra:
            f = REP / tag / fname
            if f.exists():
                T[label] = T.id.map(pd.read_csv(f).set_index("id")[col])
        Ts.append(T)
    return pd.concat(Ts) if Ts else None


def main(name, cols=False, quiet=False):
    T = frame(name)
    if T is None:
        print(f"no replica submissions for {name}")
        return None
    res = {}
    for tag, g in T.groupby("tag"):
        res[tag] = score(g, "pred")
        if not quiet:
            print(fmt(f"{name}@{tag}", res[tag]))
    res["pooled"] = score(T, "pred")
    print(fmt(f"{name} pooled", res["pooled"]))
    if cols:
        for c in [c for c in T.columns if c in ("gbm", "chronos") or c.startswith("tabpfn_")]:
            sc = score(T, c, allow_partial=True); print(fmt(f"  {c} alone", sc) + f"  coverage {sc['coverage']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--cols", action="store_true")
    a = ap.parse_args()
    main(a.name, a.cols)
