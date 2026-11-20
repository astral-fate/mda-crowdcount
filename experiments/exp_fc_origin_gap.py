"""Step 2 of the 2026-11-07 audit: do validation forecast origins look like the real ones?
For every forecast origin (recording/copy, camera, now) compute, from the rows a forecaster may use (released rows
<= now of that camera): age of the last observation, observed minutes in the 30 before now, level (median of the
last 5 observed), 15-min trend (log ratio), distance to the nearest prayer, horizon mix, camera. Real = test.csv
forecast holes; bank = bank_v2 forecast rows (test-day folds + replica copies).
  python experiments/exp_fc_origin_gap.py -> logs/fc_origin_gap.csv + printed comparison
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
REP = {"A": "20260911_1100", "C": "20260911_1100", "E": "20260911_1100",
       "B": "20260912_1100", "D": "20260912_1100", "F": "20260912_1100"}


def released(path, rec):
    te = pd.read_csv(path)
    r = te[te.id.isna() & (te.recording == rec)]
    return {c: g.set_index("minute_of_day").people.sort_index() for c, g in r.groupby("unit")}


def origin_feats(series, now):
    s = series[series.index <= now]
    if s.empty:
        return dict(age=np.nan, obs30=0, level=np.nan, trend=np.nan)
    last5 = s.iloc[-5:]
    prev = s[(s.index <= now - 15) & (s.index > now - 20)]
    return dict(age=now - s.index[-1], obs30=int((s.index > now - 30).sum()), level=float(last5.median()),
                trend=float(np.log1p(last5.median()) - np.log1p(prev.median())) if len(prev) else np.nan)


def main():
    rows = []
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    fc = te[te.kind == "forecast"]
    for rec, g in fc.groupby("recording"):
        rel = released(ROOT / "data" / "raw" / "test.csv", rec)
        for (cam, now), h in g.groupby(["unit", "now_minute_of_day"]):
            rows.append(dict(src="real", copy=rec, cam=cam, now=now, n=len(h), **origin_feats(rel[cam], now)))
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    bf = b[(b.kind == "forecast") & b["copy"].isin(list(REP) + ["20260918_1100", "20260919_1100"])]
    for cp, g in bf.groupby("copy"):
        if cp in REP:
            rel = released(ROOT / "data" / "replica" / cp / "raw" / "test.csv", REP[cp])
        else:
            rel = released(ROOT / "data" / "raw" / "test.csv", cp)
        for (cam, now), h in g.groupby(["cam", "now"]):
            if cam not in rel:
                continue
            # bank test-day folds score windows the fold itself hid: drop released rows inside (now, now+15]
            rows.append(dict(src="bank", copy=cp, cam=cam, now=now, n=len(h), **origin_feats(rel[cam], now)))
    R = pd.DataFrame(rows)
    R["day"] = R["copy"].map(lambda c: "Sat" if c in ("B", "D", "F", "20260919_1100") else "Fri")
    R.to_csv(ROOT / "logs" / "fc_origin_gap.csv", index=False)
    q = lambda x: x.quantile([.1, .5, .9]).round(1).tolist()
    for (src, day), g in R.groupby(["src", "day"]):
        print(f"{src:4s} {day}: origins {len(g):4d} | age p10/50/90 {q(g.age)} | share age>1 {np.mean(g.age > 1):.2f} "
              f"| obs in last 30 {q(g.obs30)} | level {q(g.level)} | trend {q(g.trend)} | now {q(g.now)}")


if __name__ == "__main__":
    main()


def recipe_check():
    """re-score the public forecast recipes on all bank origins vs real-like origins only (age 0, >= 12 obs in 30)."""
    O = pd.read_csv(ROOT / "logs" / "fc_origin_gap.csv")
    O = O[O.src == "bank"][["copy", "cam", "now", "age", "obs30"]]
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[b.kind == "forecast"].merge(O, on=["copy", "cam", "now"], how="inner")
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    R = {  # gbm / fine-tuned Chronos / zero-shot mean (3 models) / TabPFN v2 ; public forecast-kind score
        "v22fm (.10/.125/.375/.40)": (.10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2, 0.716),
        "v10 (.10/.50/0/.40)": (.10 * f.gbm + .50 * f.chronos + .40 * f.tabpfn_v2, 0.736),
        "TabPFN-heavy (.10/.20/0/.70)": (.10 * f.gbm + .20 * f.chronos + .70 * f.tabpfn_v2, 0.760),
        "v23c (.05/.1625/.4875/.30)": (.05 * f.gbm + .1625 * f.chronos + .4875 * zs3 + .30 * f.tabpfn_v2, 0.764),
        "TabPFN alone": (f.tabpfn_v2, None), "ft Chronos alone": (f.chronos, None), "GBM alone": (f.gbm, None),
        "zero-shot mean alone": (zs3, None)}
    src = f["copy"].map(lambda c: {"A": "11", "C": "11", "E": "11", "B": "12", "D": "12", "F": "12"}.get(c, c[6:8]))
    subsets = {"all": np.ones(len(f), bool), "real-like (age 0, obs30>=12)": ((f.age == 0) & (f.obs30 >= 12)).values,
               "stale (age>1 or obs30<12)": ((f.age > 1) | (f.obs30 < 12)).values}
    out = []
    for sname, m in subsets.items():
        for rname, (p, pub) in R.items():
            d = pd.DataFrame({"copy": f["copy"], "src": src, "e": (p - f.y).abs(), "r": (f.ref - f.y).abs()})[m]
            k = d.groupby(["src", "copy"])[["e", "r"]].sum()
            sc = (k.e / k.r).groupby(level="src").mean().mean()
            out.append(dict(subset=sname, recipe=rname, score=sc, public=pub, rows=int(m.sum())))
    T = pd.DataFrame(out)
    T.to_csv(ROOT / "logs" / "fc_origin_recipes.csv", index=False)
    print(T.pivot(index="recipe", columns="subset", values="score").round(3).assign(
        public=T.drop_duplicates("recipe").set_index("recipe").public).to_string())
    print("rows per subset:", T.drop_duplicates("subset").set_index("subset").rows.to_dict())


def noise_check(n_draw=2000, k=11, seed=0):
    """the real forecast kind is scored on ~11 origin times per day. Draw k origin times (one per hour-ish block)
    from the bank's test-day folds and real-like replica copies, score the recipes per draw, and count how often the
    public ordering (v22fm < v10 < TabPFN-heavy) appears."""
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[b.kind == "forecast"].copy()
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    rec = {"v22fm": .10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2,
           "v10": .10 * f.gbm + .50 * f.chronos + .40 * f.tabpfn_v2,
           "tab": .10 * f.gbm + .20 * f.chronos + .70 * f.tabpfn_v2}
    r = (f.ref - f.y).abs()
    E = pd.DataFrame({k_: (p - f.y).abs() for k_, p in rec.items()}).assign(r=r, copy=f["copy"].values, now=f.now.values)
    rng = np.random.default_rng(seed)
    res = []
    for cp, g in E.groupby("copy"):
        if cp.startswith("S"):
            continue
        S = g.groupby("now")[["v22fm", "v10", "tab", "r"]].sum()
        nows = S.index.values
        if len(nows) < k:
            continue
        blocks = np.array_split(np.sort(nows), k)
        for _ in range(n_draw // 8):
            pick = [rng.choice(bl) for bl in blocks]
            s = S.loc[pick].sum()
            sc = {m: s[m] / s.r for m in ("v22fm", "v10", "tab")}
            res.append(dict(copy=cp, **sc))
    R = pd.DataFrame(res)
    full = R.groupby("copy").mean().round(3)
    pub = ((R.v22fm < R.v10) & (R.v10 < R.tab)).groupby(R["copy"]).mean().round(3)
    gap = (R.tab - R.v22fm)
    print("mean over draws (= offline expectation):\n", full.to_string())
    print("share of 11-origin draws with the PUBLIC order v22fm < v10 < TabPFN-heavy:", pub.to_dict())
    print("share with v22fm better than TabPFN-heavy by >= 0.044 (public gap):",
          ((gap >= 0.044).groupby(R["copy"]).mean().round(3)).to_dict())
    print("spread of (TabPFN-heavy - v22fm) over draws, p5/p50/p95:", gap.quantile([.05, .5, .95]).round(3).tolist())
