"""Chronos-2 two-directional, covariate-conditioned gap filling for missing holes (Modal: modal_app/chronos_impute.py).

Missing holes may use the whole released table (rules), so the other cameras' values INSIDE the gap are known
future covariates. The forward task's context is the camera before the gap; the backward task is the same on
reversed time (context = after the gap). Both are zero-shot Chronos-2; they are blended by distance to each edge.
Used by pipeline.stage_gapfill -> data/preds/<name>/chronos_ms.csv
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
from common import ROOT, gpu_cmd, load, wide  # noqa: E402
from features import DAYINFO  # noqa: E402
from prayer import prayer_features  # noqa: E402

CTX = 240
COVS = ["pr_since", "pr_until", "pr_near"]


def spans(M):
    out = []
    for c, g in M.sort_values("minute_of_day").groupby("unit"):
        m = g.minute_of_day.values.astype(int)
        cut = np.r_[0, np.where(np.diff(m) > 3)[0] + 1, len(m)]
        out += [(c, int(m[a]), int(m[b - 1])) for a, b in zip(cut[:-1], cut[1:])]
    return out


def ranked_names(W, c, K):
    """the K other cameras most correlated with c on this day's released table (log levels) -> o1..oK."""
    L = np.log1p(W)
    corr = L.corr(min_periods=60)[c].drop(c).dropna().sort_values(ascending=False)
    return list(corr.index[:K])


def tasks_for(W, r, rec, M, ranked=0):
    T.weekday_of(rec, r)
    day, wd = DAYINFO[r]
    mins = W.index.values
    pf = prayer_features(day, mins, wd)
    tasks = []
    for c, s, e in spans(M):
        L = e - s + 1
        others = [o for o in W.columns if o != c]
        i0, i1 = np.searchsorted(mins, s), np.searchsorted(mins, e)
        n = len(mins)
        dirs = {"f": (np.arange(max(0, i0 - CTX), i0), np.arange(i0, i1 + 1)),           # context ends just before the gap
                "b": (np.arange(min(n - 1, i1 + CTX), i1, -1), np.arange(i1, i0 - 1, -1))}  # reversed time: ends just after it
        for direction, (ctx, fut) in dirs.items():
            y = W[c].values[ctx].astype("float32")
            if np.isfinite(y).sum() < 10:
                continue
            past = {o: W[o].values[ctx].astype("float32") for o in others}
            futc = {o: W[o].values[fut].astype("float32") for o in others}
            for k in COVS:
                past[k] = pf[k].values[ctx].astype("float32")
                futc[k] = pf[k].values[fut].astype("float32")
            if ranked:  # fixed covariate names o1..oK (neighbours by correlation) for the fine-tuned imputer
                names = ranked_names(W, c, ranked)
                nan_p, nan_f = np.full(len(ctx), np.nan, "float32"), np.full(len(fut), np.nan, "float32")
                pc = {f"o{j + 1}": (past[o] if j < len(names) and (o := names[j]) in past else nan_p) for j in range(ranked)}
                fc = {f"o{j + 1}": (futc[names[j]] if j < len(names) and names[j] in futc else nan_f) for j in range(ranked)}
                for k in COVS:
                    pc[k], fc[k] = past[k], futc[k]
                tasks.append(dict(key=(r, c, s, e, direction), L=L, target=y, past_covariates=pc, future_covariates=fc))
                continue
            keep = [k for k in past if np.isfinite(past[k]).any() and np.isfinite(futc[k]).any()]
            tasks.append(dict(key=(r, c, s, e, direction), L=L, target=y,
                              past_covariates={k: past[k] for k in keep},
                              future_covariates={k: futc[k] for k in keep}))
    return tasks


def combine(pred, M, r):
    rows = []
    for c, s, e in spans(M):
        L = e - s + 1
        f, b = pred.get((r, c, s, e, "f")), pred.get((r, c, s, e, "b"))
        b = b[::-1] if b is not None else None  # back to forward time
        for j in range(L):
            wf, wb = (L - j) / (L + 1), (j + 1) / (L + 1)
            vals = [(wf, f[j])] if f is not None else []
            vals += [(wb, b[j])] if b is not None else []
            v = sum(w * x for w, x in vals) / sum(w for w, _ in vals) if vals else np.nan
            rows.append(dict(recording=r, unit=c, minute_of_day=s + j, chronos_ms=max(v, 0.0),
                             chronos_f=f[j] if f is not None else np.nan, chronos_b=b[j] if b is not None else np.nan))
    out = pd.DataFrame(rows)
    return M[["id", "recording", "unit", "minute_of_day"]].merge(out, on=["recording", "unit", "minute_of_day"], how="left")


def run(out_csv):
    tr, te, rec = load()
    W_te = wide(te[te.id.isna()], rec)
    tasks, Ms = [], {}
    for r, W in W_te.items():
        M = te[(te.recording == r) & (te.kind == "missing")]
        Ms[r] = M
        tasks += tasks_for(W, r, rec, M)
    out_csv = Path(out_csv)
    pay, pred_path = out_csv.with_suffix(".payload.pkl"), out_csv.with_suffix(".pred.pkl")
    pickle.dump(tasks, open(pay, "wb"))
    print(f"chronos gap-fill: {len(tasks)} tasks", flush=True)
    subprocess.run(gpu_cmd("chronos_impute", pay, pred_path), cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    pred = pickle.load(open(pred_path, "rb"))
    out = pd.concat([combine(pred, M, r) for r, M in Ms.items()])
    out.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({out.chronos_ms.notna().sum()}/{len(out)} missing holes)")
    return out
