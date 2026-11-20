"""G51: Chronos-2 fine-tuned ONLY on EXTERNAL crowd/occupancy data (never our days), so it stays an own-history
forecaster (G44: own-history models transfer to real forecast holes; for them offline scores are a reliable judge).
External data (downloaded 2026-11-08 into data/external/, read as data only):
  robod/combined_Room1..5.csv     ROBOD, NUS Singapore, 5-min occupant_count and wifi_connected_devices, 181 room-days
  gym/data.csv                    UC Berkeley campus gym occupancy, ~10-min, 2015-2017
  melbourne/hourly.csv            City of Melbourne pedestrian counts, hourly, ~100 locations, 2024-11 -> 2026-11
Evaluation: our forecast origins on ALL 8 recordings (an externally trained model never sees our days, so training
days are fair test days too), univariate, prayer covariates REMOVED (the external series have none); the same
routine (scripts/local_gpu.py chronos_ft) returns zero-shot and fine-tuned predictions on identical tasks.
Score per recording = sum|pred - y| / sum|last value - y| over h = 1..15; pass bar: fine-tuned better than zero-shot
by > 0.01 on the mean and on most recordings.
  python experiments/exp_external_chronos.py build      -> data/cache/ext_chronos_payload.pkl
  MDA_GPU=local python scripts/local_gpu.py chronos_ft --payload data/cache/ext_chronos_payload.pkl \
        --out data/cache/ext_chronos_pred.pkl --run ext
  python experiments/exp_external_chronos.py score
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXT, CACHE = ROOT / "data" / "external", ROOT / "data" / "cache"


def ext_series(rng):
    out = []
    for f in sorted((EXT / "robod").glob("combined_Room*.csv")):
        d = pd.read_csv(f, usecols=["timestamp", "occupant_count [number]", "wifi_connected_devices [number]"])
        d["ts"] = pd.to_datetime(d.timestamp.str[:16])
        for col in ("occupant_count [number]", "wifi_connected_devices [number]"):
            s = d.set_index("ts")[col].astype(float)
            for day, g in s.groupby(s.index.date):
                if len(g) >= 200 and g.max() >= 3:
                    out.append(g.values.astype("float32"))
    g = pd.read_csv(EXT / "gym" / "data.csv", usecols=["number_people", "date"])
    g["ts"] = pd.to_datetime(g.date.str[:19])
    s = g.set_index("ts").number_people.resample("10min").mean().interpolate(limit=3)
    for day, x in s.groupby(s.index.date):
        x = x.dropna()
        if len(x) >= 60:
            out.append(x.values.astype("float32"))
    m = pd.read_csv(EXT / "melbourne" / "hourly.csv", encoding="utf-8-sig")
    m["t"] = pd.to_datetime(m.sensing_date) + pd.to_timedelta(m.hourday, unit="h")
    locs = m.groupby("location_id").pedestriancount.sum().sort_values(ascending=False).index[:60]
    for loc in locs:
        x = m[m.location_id == loc].set_index("t").pedestriancount.sort_index().asfreq("h")
        x = x.interpolate(limit=2).dropna()
        for start in rng.choice(max(len(x) - 24 * 21, 1), size=3, replace=False):
            out.append(x.values[start:start + 24 * 21].astype("float32"))
    return out


def build():
    from chronos_ft_tasks import split_tasks
    rng = np.random.default_rng(0)
    train = [{"target": t} for t in ext_series(rng)]
    cv = pickle.load(open(CACHE / "chronos_tasks_cv.pkl", "rb"))
    ev = [dict(t, key=("eval", *t["key"]), past_covariates={}, future_covariates={}) for t in split_tasks(cv)]
    pickle.dump({"ext": {"train": train, "eval": ev, "test": []}}, open(CACHE / "ext_chronos_payload.pkl", "wb"))
    lens = [len(t["target"]) for t in train]
    print(f"external training series: {len(train)} (total {sum(lens):,} points, median length {int(np.median(lens))}); "
          f"evaluation tasks: {len(ev)} univariate on {len({t['key'][1] for t in ev})} recordings")


def score():
    from common import load, wide
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    P = pickle.load(open(CACHE / "ext_chronos_pred.pkl", "rb"))["ext"]
    rows = []
    for key, z in P["zero"].items():
        _, r, now, cam = key
        w = W[r][cam]
        hist = w[w.index <= now].dropna()
        if hist.empty:
            continue
        ref = hist.iloc[-1]
        y = w.reindex(range(int(now) + 1, int(now) + 16)).values
        ok = ~np.isnan(y)
        if not ok.any():
            continue
        f = P["ft"][key]
        rows.append(dict(rec=r, e_zero=np.abs(np.asarray(z)[:15][ok] - y[ok]).sum(), e_ft=np.abs(np.asarray(f)[:15][ok] - y[ok]).sum(),
                         e_ref=np.abs(ref - y[ok]).sum()))
    R = pd.DataFrame(rows).groupby("rec")[["e_zero", "e_ft", "e_ref"]].sum()
    R["zero-shot"] = R.e_zero / R.e_ref
    R["external fine-tune"] = R.e_ft / R.e_ref
    print(R[["zero-shot", "external fine-tune"]].round(3).to_string())
    full = [r for r in R.index if r.endswith("_1100")]
    for name, idx in (("all 8 recordings", R.index), ("4 full-length days", full)):
        a, b = R.loc[idx, "zero-shot"].mean(), R.loc[idx, "external fine-tune"].mean()
        print(f"{name}: zero-shot {a:.3f} -> external fine-tune {b:.3f} ({b - a:+.3f}); better on "
              f"{int((R.loc[idx, 'external fine-tune'] < R.loc[idx, 'zero-shot']).sum())}/{len(idx)}")


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
