"""G72 (2026-11-20): TimesFM-3 (Google, Aug 2026; 330M; native multivariate + covariates) as the TimesFM member of
v22fm's zero-shot forecast slot, on the SAME tasks TimesFM-2.5 ran on (data/cache/fm_tasks.pkl = both test days'
rehearsal ("eval") + real ("test") holes; fm_tasks_replica.pkl = replica copies A-F, S1-S4).
Weights google/timesfm-3.0-pytorch (TimesFM non-commercial licence v1.0, like the TabPFN 2.5-3.5 weights already in the
camera D model). Library: `pip install --no-deps --target .lib_tfm3 timesfm==3.0.2` (main env untouched).

Variants
  t3u  univariate: the camera's own history up to `now` (exactly TimesFM-2.5's input)
  t3c  + past-only covariates: every other camera's released counts over the same minutes (all <= now; forecast inputs
       may use every camera at or before now, host answer in discussion 759494), channels with < 25% coverage dropped
       (set before any scoring: test-day mornings release only 36-50% of each camera's minutes),
       gaps interpolated; + past-and-future covariates: prayer clock (minutes since the last adhan, minutes to the next;
       dhuhr/asr/maghrib/isha, src/prayer.py; known in advance)

PRE-REGISTERED (written before running): candidate = the better of {t3u, t3c} REPLACING timesfm in v22fm's zero-shot
slot (zs = mean(chronos_zs, X, moirai); weights gbm .10 / ft Chronos .125 / zs .375 / TabPFN v2 .40 unchanged).
On bank_v2 forecast rows of folds A-F + Fri18 + Sat19 it must beat v22fm by > 0.01 on the 8-fold mean AND in >= 6/8
folds including both test-day folds (same bar as G69). Reported only: X alone, X added as a 4th slot member, X as the
whole slot.
  python experiments/exp_timesfm3_fc.py run t3u|t3c   (resumable per task file)
  python experiments/exp_timesfm3_fc.py score
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
C = ROOT / "data" / "cache"
H = 15
CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
FOLDS = ["A", "B", "C", "D", "E", "F", "20260918_1100", "20260919_1100"]
FILES = {"": "fm_tasks.pkl", "_replica": "fm_tasks_replica.pkl"}


def table(day):
    if day.startswith("2026"):
        t = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
        t = t[t.recording == day]
    else:
        t = pd.read_csv(ROOT / "data" / "replica" / day / "raw" / "test.csv")
    date = pd.Timestamp(t.day.iloc[0]).date()
    rel = t[t.people.notna()].pivot_table(index="minute_of_day", columns="unit", values="people")
    return rel, date


def fill(v):
    v = np.asarray(v, dtype="float32")
    ok = ~np.isnan(v)
    if ok.all():
        return v
    idx = np.arange(len(v))
    return np.interp(idx, idx[ok], v[ok]).astype("float32")


def prayer_clock(date, mins):
    from prayer import prayer_times
    pt = prayer_times(date)
    ad = np.array(sorted(pt[n] for n in ("fajr", "dhuhr", "asr", "maghrib", "isha")))
    m = np.asarray(mins, float)[:, None]
    since = np.where(m >= ad, m - ad, np.inf).min(1)
    until = np.where(m <= ad, ad - m, np.inf).min(1)
    return np.stack([np.clip(since, 0, 120), np.clip(until, 0, 120)]).astype("float32")


def inputs(tasks, day, variant):
    rel, date = table(day) if variant == "t3c" else (None, None)
    ctx, po, pf = [], [], []
    for key, hist in tasks:
        y = fill(hist)
        ctx.append(y)
        if variant == "t3u":
            po.append(None); pf.append(None)
            continue
        now, cam, L = int(key[2]), key[3], len(y)
        mins = np.arange(now - L + 1, now + 1)
        R = rel.reindex(mins)
        ch = [fill(R[c].values) for c in CAMS if c != cam and c in R and R[c].notna().mean() >= 0.25]
        po.append(np.stack(ch) if ch else None)
        pf.append(prayer_clock(date, np.arange(now - L + 1, now + H + 1)))
    return ctx, po, pf


def run(variant):
    sys.path.insert(0, str(ROOT / ".lib_tfm3"))
    from timesfm3 import TimesFM3Forecaster
    m = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cuda")
    for suf, fname in FILES.items():
        out = C / f"fm_timesfm3{variant[-1]}{suf}.pkl"
        if out.exists():
            print("exists, skip", out.name, flush=True)
            continue
        P = pickle.load(open(C / fname, "rb"))
        res, t0 = {}, time.time()
        for day, tasks in P.items():
            ctx, po, pf = inputs(tasks, day, variant)
            preds = [None] * len(ctx)
            nch = lambda i: -1 if po[i] is None else po[i].shape[0]  # noqa: E731  (a batch needs equal channel counts)
            for c in sorted({nch(i) for i in range(len(ctx))}):
                idx = [i for i in range(len(ctx)) if nch(i) == c]
                for j in range(0, len(idx), 32):
                    part = idx[j:j + 32]
                    outs = list(m.predict_batch(contexts=[ctx[i] for i in part], horizon=H,
                                                past_only_covariates=[po[i] for i in part],
                                                past_future_covariates=[pf[i] for i in part], make_positive=True))
                    for i, o in zip(part, outs):
                        preds[i] = np.asarray(o.forecast, float).reshape(-1)[:H]
            res[day] = {"zero": {t[0]: [max(float(v), 0.0) for v in p] for t, p in zip(tasks, preds)}, "ft": {}}
            print(variant, day, len(tasks), "tasks", f"{time.time() - t0:.0f}s", flush=True)
        pickle.dump(res, open(out, "wb"), protocol=4)
        print("wrote", out.name, flush=True)


def long(files, name):
    rows = {}
    for f in files:
        for _, r in pickle.load(open(f, "rb")).items():
            for k, v in r["zero"].items():
                if k[0] != "eval":
                    continue
                for h, x in enumerate(np.asarray(v, float).reshape(-1)[:H], start=1):
                    rows[(k[1], int(k[2]), k[3], h)] = max(x, 0.0)
    return pd.DataFrame([(*k, v) for k, v in rows.items()], columns=["copy", "now", "cam", "h", name])


def score():
    b = pd.read_pickle(C / "bank_v2.pkl")
    b = b[(b.kind == "forecast") & b["copy"].isin(FOLDS)].dropna(subset=["y", "ref"]).copy()
    b["now"] = b.now.astype(int); b["h"] = b.h.astype(int)
    # sanity: the join rebuilds the bank's own TimesFM-2.5 column from its task files
    chk = b.merge(long([C / "fm_timesfm.pkl", C / "fm_timesfm_replica.pkl"], "tfm25"), on=["copy", "now", "cam", "h"],
                  how="left")
    d = (chk.tfm25 - chk.timesfm).abs()
    print(f"join check vs bank timesfm: coverage {chk.tfm25.notna().mean():.3f}, max |diff| {d.max():.2e}")
    assert d.max() < 1e-3
    for v in ("u", "c"):
        f = [C / f"fm_timesfm3{v}.pkl", C / f"fm_timesfm3{v}_replica.pkl"]
        b = b.merge(long(f, f"t3{v}"), on=["copy", "now", "cam", "h"], how="left")
        print(f"t3{v} coverage {b[f't3{v}'].notna().mean():.3f}")
        b[f"t3{v}"] = b[f"t3{v}"].fillna(b.timesfm)
    base = lambda zs: 0.10 * b.gbm + 0.125 * b.chronos + 0.375 * zs + 0.40 * b.tabpfn_v2  # noqa: E731
    V = {"v22fm": base(b[["chronos_zs", "timesfm", "moirai"]].mean(1)), "tfm25_alone": b.timesfm}
    for v in ("t3u", "t3c"):
        V[f"rep_{v}"] = base(b[["chronos_zs", v, "moirai"]].mean(1))
        V[f"add_{v}"] = base(b[["chronos_zs", "timesfm", "moirai", v]].mean(1))
        V[f"slot_{v}"] = base(b[v])
        V[f"{v}_alone"] = b[v]
    rows = []
    for copy, g in b.groupby("copy"):
        den = np.abs(g.ref - g.y).sum()
        rows.append({"fold": copy, "n": len(g), **{k: float(np.abs(x[g.index] - g.y).sum() / den) for k, x in V.items()}})
    R = pd.DataFrame(rows).set_index("fold").loc[FOLDS]
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())
    mean = R.drop(columns="n").mean()
    print(mean.round(4).to_string())
    best = min(["rep_t3u", "rep_t3c"], key=lambda k: mean[k])
    dlt, w = mean[best] - mean.v22fm, int((R[best] < R.v22fm).sum())
    td = bool((R.loc[FOLDS[-2:], best] < R.loc[FOLDS[-2:], "v22fm"]).all())
    print(f"VERDICT G72 best={best} vs v22fm {dlt:+.4f}, better in {w}/8 folds, both test-day folds: {td} -> "
          + ("PASS" if dlt < -0.01 and w >= 6 and td else "FAIL") + " (bar: < -0.01, >= 6/8, both test days)")
    R.to_csv(ROOT / "logs" / "timesfm3_fc.csv")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "score": score}[sys.argv[1]]()
