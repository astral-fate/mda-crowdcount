"""Two-way gap-fill tasks for univariate foundation models (missing holes), exported as plain lists for .venv_fm.

Sets (same gaps as the rest of the project):
  prod  the real test missing holes (released rows only)
  rep   replica days 0911 / 0912 (training days cut with the real test layout)
  td    test-day folds: simulated gaps on the test days' released rows (rounds of scripts/chronos_imputer.py)
Each gap -> a forward task (history up to the gap) and a backward task (time-reversed history after the gap),
horizon L = gap length; scripts/fm_forecast.py predicts them, `collect` recombines them by position in the gap.
  python scripts/fm_gap_tasks.py build      -> data/cache/fm_gap_tasks.pkl
  python scripts/fm_gap_tasks.py collect    -> data/cache/fm_gap_<model>.pkl -> data/cache/fm_ms_rows.pkl (bank rows),
                                               data/cache/fm_ms_test.csv (real holes)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import chronos_imputer as CI  # noqa: E402
import gapfill as G  # noqa: E402
from common import load, wide  # noqa: E402

C = ROOT / "data" / "cache"
MODELS = ["chronos_zs", "bolt", "timesfm", "moirai"]


def sets():
    tr, te, rec = load()
    W_all = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    out = []  # (set tag, recording, W with the gaps blank, M = gap rows with id/recording/unit/minute_of_day)
    for r, W in wide(te[te.id.isna()], rec).items():
        out.append((("prod",), r, W, te[(te.recording == r) & (te.kind == "missing")]))
    for tag, r in (("A", "20260911_1100"), ("B", "20260912_1100")):
        raw = ROOT / "data" / "replica" / tag / "raw"
        rte, rrec = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "recordings.csv")
        (R, W), = wide(rte[rte.id.isna()], rrec).items()
        out.append((("rep",), R, W, rte[(rte.recording == R) & (rte.kind == "missing")]))
    for hold in CI.TESTDAYS:
        frames = pickle.load(open(C / "ms_v2_frames.pkl", "rb"))
        for (h, k), _ in frames.items():
            if h != hold:
                continue
            w = W_all[hold].dropna(axis=1, how="all")
            CI.T.RNG = np.random.default_rng(900 + k)
            eg = CI.T.simulate_gaps(w, 40)
            Wb = w.copy()
            for c, s, e in eg:
                Wb.loc[s:e, c] = np.nan
            M = pd.DataFrame([dict(id=f"{c}|{m}", recording=hold, unit=c, minute_of_day=m) for c, s, e in eg for m in range(s, e + 1)])
            out.append((("td", k), hold, Wb, M))
    return out, rec


def build():
    S, rec = sets()
    tasks = []
    for tag, r, W, M in S:
        for t in G.tasks_for(W, r, rec, M):
            tasks.append((tag + tuple(t["key"]), [float(v) for v in t["target"]], int(t["L"])))
    pickle.dump({"all": tasks}, open(C / "fm_gap_tasks.pkl", "wb"), protocol=4)
    print(len(tasks), "gap tasks")


def collect():
    S, _ = sets()
    preds = {m: pickle.load(open(C / f"fm_gap_{m}.pkl", "rb"))["all"]["zero"] for m in MODELS}
    rows, prod = [], []
    for tag, r, W, M in S:
        parts = {}
        for m in MODELS:
            sub = {k[len(tag):]: np.asarray(v, float) for k, v in preds[m].items() if k[:len(tag)] == tag}
            parts[m] = G.combine(sub, M, r).set_index("id").chronos_ms
        df = pd.DataFrame(parts)
        df["fm_ms"] = df[MODELS].mean(axis=1)
        df = df.join(M.set_index("id")[["recording", "unit", "minute_of_day"]])
        if tag[0] == "prod":
            prod.append(df.reset_index()[["id", "fm_ms"] + MODELS])
        else:
            rows.append(pd.DataFrame({"day": r, "round": float(tag[1]) if tag[0] == "td" else np.nan, "cam": df.unit.values,
                                      "tod": df.minute_of_day.values, **{c: df[c].values for c in ["fm_ms"] + MODELS}}))
    pd.concat(rows).to_pickle(C / "fm_ms_rows.pkl")
    pd.concat(prod).to_csv(C / "fm_ms_test.csv", index=False)
    print("collected", sum(map(len, rows)), "validation rows,", sum(map(len, prod)), "test holes")


if __name__ == "__main__":
    {"build": build, "collect": collect}[sys.argv[1]]()
