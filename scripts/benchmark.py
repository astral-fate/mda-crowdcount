"""Internal benchmark: is a change real, and could the leaderboard even see it?

For a candidate vs a baseline, per hole kind, on the real test-day folds (validation bank v2, the two test days):
  offline delta      candidate - baseline (MAE / reference MAE; negative = better)
  offline SE         how much that delta wobbles if the offline windows were resampled (bootstrap over groups)
  public spread      how much the SAME true difference can move on the leaderboard by chance, given how few
                     independent groups the real test has for that kind (forecast windows, hidden-future windows,
                     hidden camera-days, missing gaps); computed for the full test and for a 50% public split
  P(better)          share of offline resamples where the candidate wins
Final-score effect = per-kind delta / 4.

Groups: forecast / hidden-future = one (day, now, camera) window; hidden = one (day, hidden set, camera); missing = one
gap. Real test group counts are read from data/raw/test.csv.

  python scripts/benchmark.py                 -> the reference comparisons (v10 vs v22fm, v22fm vs v27ms, v27ms vs v30cf)
  import benchmark; benchmark.compare(frame, "cand", "base")   for any frame of bank rows with two prediction columns
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import backtest_validation as V  # noqa: E402

TEST = ["20260918_1100", "20260919_1100"]
KINDS = V.KINDS


def groups(b):
    """group id per row (the unit whose errors move together)."""
    g = pd.Series("", index=b.index)
    fh = b.kind.isin(["forecast", "hidden-future"])
    g[fh] = b.loc[fh, ["day", "now", "cam", "hid"]].apply(lambda r: "|".join(map(str, r)), axis=1)
    h = b.kind == "hidden"
    g[h] = b.loc[h, ["day", "hid", "cam"]].apply(lambda r: "|".join(map(str, r)), axis=1)
    m = b.kind == "missing"
    s = b[m].sort_values(["day", "round", "cam", "tod"])
    gid = ((s.tod.diff() != 1) | (s.cam != s.cam.shift()) | (s["round"] != s["round"].shift())).cumsum()
    g[s.index] = "m" + gid.astype(str)
    return g


def real_group_counts():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()]
    out = {"forecast": h[h.kind == "forecast"].groupby(["recording", "now_minute_of_day", "unit"]).ngroups,
           "hidden-future": h[h.kind == "hidden-future"].groupby(["recording", "now_minute_of_day", "unit"]).ngroups,
           "hidden": h[h.kind == "hidden"].groupby(["recording", "unit"]).ngroups}
    m = h[h.kind == "missing"].sort_values(["recording", "unit", "minute_of_day"])
    out["missing"] = int(((m.minute_of_day.diff() > 3) | (m.unit != m.unit.shift())).sum())
    return out


def compare(b, cand, base, n_boot=3000, seed=0):
    """per-kind table for candidate column `cand` vs baseline column `base` on bank rows `b` (test days)."""
    rng = np.random.default_rng(seed)
    real = real_group_counts()
    b = b[b[[cand, base]].notna().all(axis=1)].copy()
    b["g"] = groups(b)
    rows = []
    for k in KINDS:
        x = b[b.kind == k]
        if x.empty:
            continue
        G = x.assign(ec=np.abs(x[cand] - x.y), eb=np.abs(x[base] - x.y), r=np.abs(x.ref - x.y)) \
             .groupby("g")[["ec", "eb", "r"]].sum().values
        delta = (G[:, 0].sum() - G[:, 1].sum()) / G[:, 2].sum()
        boot = lambda n: np.array([(lambda s: (s[:, 0].sum() - s[:, 1].sum()) / s[:, 2].sum())(
            G[rng.integers(0, len(G), n)]) for _ in range(n_boot)])
        off = boot(len(G))
        pub_full, pub_half = boot(real[k]).std(), boot(max(real[k] // 2, 1)).std()
        rows.append({"kind": k, "offline groups": len(G), "real test groups": real[k],
                     "offline delta": delta, "offline SE": off.std(), "P(better)": float((off < 0).mean()),
                     "public spread (full)": pub_full, "public spread (50%)": pub_half,
                     "final-score delta": delta / 4})
    T = pd.DataFrame(rows)
    return T


def bank_test():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    return b[b["copy"].isin(TEST)].reset_index(drop=True)


def main():
    pd.set_option("display.width", 220)
    b = bank_test()
    for n in ("v10", "v22fm", "v27ms"):
        b[n] = V.predict(b, V.RECIPES[n])
    hf = ROOT / "logs" / "change_model_hf.pkl"  # v30cf hidden-future from experiments/exp_change_model.py
    if hf.exists():
        H = pd.read_pickle(hf)[["ramp_blind"]]
        b["v30cf"] = b.v27ms
        idx = H.index.intersection(b.index[b.kind == "hidden-future"])
        ok = H.loc[idx, "ramp_blind"].notna()
        b.loc[idx[ok.values], "v30cf"] = 0.7 * b.loc[idx[ok.values], "v27ms"] + 0.3 * H.loc[idx[ok.values], "ramp_blind"]
    print("real test groups per kind:", real_group_counts())
    for cand, base, note in (("v22fm", "v10", "forecast: 4 forecasting models averaged vs fine-tuned Chronos (public: -0.020)"),
                             ("v27ms", "v22fm", "missing weights (public: -0.020)"),
                             ("v30cf", "v27ms", "hidden-future change model (not submitted)")):
        if cand not in b:
            continue
        T = compare(b, cand, base)
        T = T[T["offline delta"].abs() > 1e-9]
        print(f"\n{cand} vs {base}: {note}")
        print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
