"""Zero-shot Chronos-2 forecasts WITH the other cameras as past covariates (multivariate context), prayer features as
known-future covariates. Same tasks as the other foundation models (data/cache/fm_tasks.pkl: eval = validation nows
on the test days, test = real forecast holes); only rows at or before `now` are used.
  python scripts/chronos_mv_zs.py   -> data/cache/fm_chronos_mv.pkl ({day: {"zero": {key: 15 values}}})
  python scripts/chronos_mv_zs.py --replica   -> data/cache/fm_chronos_mv_replica.pkl (replica copies, bank v2)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prayer import prayer_features  # noqa: E402

COVS = ["pr_since", "pr_until", "pr_near"]


def day_frame(day, replica):
    """released rows (wide) + (date, weekday) of a test day, or of a replica copy when replica=True (day = copy tag)."""
    raw = ROOT / "data" / "replica" / day / "raw" if replica else ROOT / "data" / "raw"
    te, rec = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "recordings.csv")
    r = rec[rec.split == "test"].recording.iloc[0] if replica else day
    rel = te[te.id.isna() & (te.recording == r)]
    info = rec.set_index("recording").loc[r]
    return rel.pivot_table(index="minute_of_day", columns="unit", values="people"), info["day"], info["weekday"]


def main(replica=False):
    from chronos import Chronos2Pipeline
    T = pickle.load(open(ROOT / "data" / "cache" / ("fm_tasks_replica.pkl" if replica else "fm_tasks.pkl"), "rb"))
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    res = {}
    for day, tasks in T.items():
        W, date, wd = day_frame(day, replica)
        W = W.reindex(range(int(W.index.min()), int(W.index.max()) + 16))
        pf = prayer_features(date, W.index.values, wd).set_index(W.index)
        items, keys = [], []
        for key, tgt in tasks:
            now, cam = int(key[2]), key[3]
            n = len(tgt)
            idx = np.arange(now - n + 1, now + 1)
            fut = np.arange(now + 1, now + 16)
            past = {c: W[c].reindex(idx).values.astype("float32") for c in W.columns if c != cam}
            past = {c: v for c, v in past.items() if np.isfinite(v).sum() >= 5}
            for k in COVS:
                past[k] = pf[k].reindex(idx).values.astype("float32")
            futc = {k: pf[k].reindex(fut).values.astype("float32") for k in COVS}
            items.append({"target": np.asarray(tgt, "float32"), "past_covariates": past,
                          "future_covariates": {**{c: None for c in past if c not in COVS}, **futc}})
            keys.append(key)
        out = {}
        for i in range(len(items)):  # one at a time: covariate sets differ between tasks
            q, _ = pipe.predict_quantiles([items[i]], prediction_length=15, quantile_levels=[0.5])
            out[keys[i]] = [max(float(v), 0.0) for v in q[0][..., 0].reshape(-1)]
        res[day] = {"zero": out, "ft": {}}
        print(day, len(out), "tasks", flush=True)
    out = ROOT / "data" / "cache" / ("fm_chronos_mv_replica.pkl" if replica else "fm_chronos_mv.pkl")
    pickle.dump(res, open(out, "wb"), protocol=4)
    print("wrote", out)


if __name__ == "__main__":
    main(replica="--replica" in sys.argv)
