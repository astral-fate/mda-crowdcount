"""G75 (2026-11-20): TabPFN-TS-3 (PriorLabs tabpfn-time-series 1.4.0, TabPFN v3.5 checkpoint, temporal features) in the
zero-shot forecast slot. Same harness as G72/G73 (experiments/exp_timesfm3_fc.py: same tasks, inputs, scoring).
  library: pip install --no-deps --target .lib_tfts tabpfn-time-series gluonts   (main env untouched)
Variants: tfu = own history only; tfc = + prayer clock (since/until adhan) as KNOWN future covariates.
(Other cameras cannot be used: TabPFN-TS ignores covariates without future values.)
PRE-REGISTERED (written before running): candidate = the better of {tfu, tfc} REPLACING timesfm in v22fm's slot;
bar as G72/G73: beat v22fm by > 0.01 on the 8-fold mean (A-F + Fri18 + Sat19) AND in >= 6/8 folds incl. both
test-day folds. Reported only: alone, added as a 4th slot member.
  python experiments/exp_tabpfnts_fc.py run tfu|tfc [limit]
  python experiments/exp_tabpfnts_fc.py score
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import exp_timesfm3_fc as G72  # noqa: E402

C, H, FOLDS = G72.C, G72.H, G72.FOLDS
NEW = ["tfu", "tfc"]
T0 = pd.Timestamp("2026-01-01")


def run(variant, limit=None):
    sys.path.insert(0, str(ROOT / ".lib_tfts"))
    from tabpfn_time_series import TabPFNTSPipeline
    pipe = TabPFNTSPipeline(compile=False)
    for suf, fname in G72.FILES.items():
        out = C / f"fm_{variant}{suf}.pkl"
        if out.exists() and limit is None:
            print("exists, skip", out.name, flush=True)
            continue
        P = pickle.load(open(C / fname, "rb"))
        res, t0 = {}, time.time()
        for day, tasks in P.items():
            tasks = tasks[:limit] if limit else tasks
            date = G72.table(day)[1] if variant == "tfc" else None
            cdf, fdf = [], []
            for i, (key, hist) in enumerate(tasks):
                y = G72.fill(hist); now, L = int(key[2]), len(y)
                mins = np.arange(now - L + 1, now + H + 1)
                ts = T0 + pd.to_timedelta(mins, unit="min")
                c = pd.DataFrame({"item_id": i, "timestamp": ts[:L], "target": y})
                f = pd.DataFrame({"item_id": i, "timestamp": ts[L:]})
                if variant == "tfc":
                    pc = G72.prayer_clock(date, mins)
                    c["since"], c["until"] = pc[0, :L], pc[1, :L]
                    f["since"], f["until"] = pc[0, L:], pc[1, L:]
                cdf.append(c); fdf.append(f)
            pr = pipe.predict_df(pd.concat(cdf), future_df=pd.concat(fdf), quantiles=[0.5]).reset_index()
            pr = pr.sort_values(["item_id", "timestamp"])
            res[day] = {"zero": {t[0]: [float(max(v, 0)) for v in pr[pr.item_id == i].target.values[:H]]
                                 for i, t in enumerate(tasks)}, "ft": {}}
            print(variant, day, len(tasks), "tasks", f"{time.time() - t0:.0f}s", flush=True)
        if limit is None:
            pickle.dump(res, open(out, "wb"), protocol=4)
            print("wrote", out.name, flush=True)
        else:
            print("smoke ok", {d: list(v["zero"].values())[0][:3] for d, v in res.items()})
            return


def score():
    b = pd.read_pickle(C / "bank_v2.pkl")
    b = b[(b.kind == "forecast") & b["copy"].isin(FOLDS)].dropna(subset=["y", "ref"]).copy()
    b["now"] = b.now.astype(int); b["h"] = b.h.astype(int)
    for v in NEW:
        b = b.merge(G72.long([C / f"fm_{v}.pkl", C / f"fm_{v}_replica.pkl"], v), on=["copy", "now", "cam", "h"], how="left")
        print(f"{v} coverage {b[v].notna().mean():.3f}")
        b[v] = b[v].fillna(b.timesfm)
    base = lambda zs: 0.10 * b.gbm + 0.125 * b.chronos + 0.375 * zs + 0.40 * b.tabpfn_v2  # noqa: E731
    V = {"v22fm": base(b[["chronos_zs", "timesfm", "moirai"]].mean(1)), "tfm25_alone": b.timesfm}
    for v in NEW:
        V[f"rep_{v}"] = base(b[["chronos_zs", v, "moirai"]].mean(1))
        V[f"add_{v}"] = base(b[["chronos_zs", "timesfm", "moirai", v]].mean(1))
        V[f"{v}_alone"] = b[v]
    rows = []
    for copy, g in b.groupby("copy"):
        den = np.abs(g.ref - g.y).sum()
        rows.append({"fold": copy, **{k: float(np.abs(x[g.index] - g.y).sum() / den) for k, x in V.items()}})
    R = pd.DataFrame(rows).set_index("fold").loc[FOLDS]
    pd.set_option("display.width", 300)
    print(R.round(4).to_string())
    mean = R.mean()
    print(mean.round(4).to_string())
    best = min([f"rep_{v}" for v in NEW], key=lambda k: mean[k])
    dlt, w = mean[best] - mean.v22fm, int((R[best] < R.v22fm).sum())
    td = bool((R.loc[FOLDS[-2:], best] < R.loc[FOLDS[-2:], "v22fm"]).all())
    print(f"VERDICT G75 best={best} vs v22fm {dlt:+.4f}, better in {w}/8 folds, both test-day folds: {td} -> "
          + ("PASS" if dlt < -0.01 and w >= 6 and td else "FAIL") + " (bar: < -0.01, >= 6/8, both test days)")
    R.to_csv(ROOT / "logs" / "tabpfnts_fc.csv")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        score()
