"""SPIKE (throwaway analysis): do cameras lead each other (crowd flow)? All released rows (train days + test days'
released rows), past-only quantities at each minute t.

  src_chg(t)  = log level now - log level 10 min ago, for the source camera (3-min past median as level)
  dst_past(t) = the same for the destination camera
  dst_fut(t)  = log mean(next 15 min) - log value now, for the destination camera (what a forecast must predict)

Per ordered pair (src -> dst): partial correlation of src_chg with dst_fut after removing what dst_past explains, and
the lag (0-20 min) at which src's 5-min changes best match dst's. Overall: R^2 of dst_fut from own past only, + other
cameras' past changes, + prayer clock (linear, pooled, 2-fold by test day vs rest).
  python experiments/exp_crowd_flow.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prayer import prayer_features  # noqa: E402

CAMS = [f"cam_{c}" for c in "ABCDEFGH"]


def wide_all():
    tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rel = pd.concat([tr, te[te.id.isna()]])
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv").set_index("recording")
    out = {}
    for r, g in rel.groupby("recording"):
        W = g.pivot_table(index="minute_of_day", columns="unit", values="people")
        out[r] = W.reindex(range(int(W.index.min()), int(W.index.max()) + 1))
    return out, rec


def quantities(W):
    L = np.log1p(W)
    lvl = L.rolling(3, min_periods=2).median()  # past-only level
    chg = lvl - lvl.shift(10)
    fut = np.log1p(W[::-1].rolling(15, min_periods=11).mean()[::-1].shift(-1)) - L
    return chg, fut


def main():
    Ws, rec = wide_all()
    rows = []
    for r, W in Ws.items():
        chg, fut = quantities(W)
        pf = prayer_features(rec.at[r, "day"], W.index.values, rec.at[r, "weekday"])
        rel = np.where(pf.pr_since.values <= pf.pr_until.values, pf.pr_since.values, -pf.pr_until.values)
        for c in [c for c in CAMS if c in W.columns]:
            d = pd.DataFrame({"rec": r, "dst": c, "t": W.index, "fut": fut[c].values, "own": chg[c].values,
                              "rel": rel, "test": r.startswith("202609") and r[6:8] in ("18", "19")})
            for s in CAMS:
                d[f"src_{s}"] = chg[s].values if (s in W.columns and s != c) else np.nan
            rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D = D[D.fut.notna() & D.own.notna()]
    # pairwise partial correlations
    pairs = []
    for c, g in D.groupby("dst"):
        res = g.fut - np.polyval(np.polyfit(g.own, g.fut, 1), g.own)
        for s in CAMS:
            x = g[f"src_{s}"]
            ok = x.notna()
            if s == c or ok.sum() < 500:
                continue
            pairs.append({"src": s, "dst": c, "partial_corr": np.corrcoef(x[ok], res[ok])[0, 1], "n": int(ok.sum())})
    P = pd.DataFrame(pairs).sort_values("partial_corr", key=abs, ascending=False)
    # lead time: 5-min changes of src at t-L vs dst at t
    lead = []
    for _, p in P.head(12).iterrows():
        best = (0, 0.0)
        for Lg in range(0, 21):
            xs, ys = [], []
            for W in Ws.values():
                if p.src in W and p.dst in W:
                    a = np.log1p(W[p.src]).rolling(3, min_periods=2).median().diff(5).shift(Lg)
                    b = np.log1p(W[p.dst]).rolling(3, min_periods=2).median().diff(5)
                    ok = a.notna() & b.notna()
                    xs.append(a[ok]); ys.append(b[ok])
            cc = np.corrcoef(pd.concat(xs), pd.concat(ys))[0, 1]
            if abs(cc) > abs(best[1]):
                best = (Lg, cc)
        lead.append({"src": p.src, "dst": p.dst, "best_lag_min": best[0], "corr_at_lag": best[1]})
    print("strongest source -> destination links (partial corr with dst's next-15-min change, beyond its own trend):")
    print(P.head(12).round(3).to_string(index=False))
    print("\nlead time of those links (5-min changes):")
    print(pd.DataFrame(lead).round(3).to_string(index=False))
    # how much of the change is predictable, linear, train on non-test recordings -> score on test days
    feats = {"own trend only": ["own"], "+ other cameras": ["own"] + [f"src_{s}" for s in CAMS],
             "+ prayer clock": ["own"] + [f"src_{s}" for s in CAMS] + ["rel_s", "rel_c"]}
    D["rel_s"], D["rel_c"] = np.sin(D.rel / 90 * np.pi), np.cos(D.rel / 90 * np.pi)
    print("\nshare of the next-15-min change explained (R^2 on the test days, model fit on all other days):")
    for name, cols in feats.items():
        X = D[cols].fillna(0).values
        X = np.c_[X, np.ones(len(X))]
        tr, te = ~D.test.values, D.test.values
        w = np.linalg.lstsq(X[tr], D.fut.values[tr], rcond=None)[0]
        pred = X[te] @ w
        y = D.fut.values[te]
        print(f"  {name:18s} R^2 = {1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2):.3f}")
    P.to_csv(ROOT / "logs" / "crowd_flow_pairs.csv", index=False)


if __name__ == "__main__":
    main()
