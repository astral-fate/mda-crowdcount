"""Do forecast origins whose LAST observed minute is a glitch (sharp one-minute jump vs the median of the 5 before)
score worse, and does anchoring on a short median fix them? Bank forecast rows (test-day folds + replica copies),
history = released rows <= now. Fix tested: prediction x (median of last 3 obs / last obs) at glitch origins only.
  python experiments/exp_fc_glitch.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from exp_fc_origin_gap import REP, released  # noqa: E402


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[(b.kind == "forecast") & b["copy"].isin(list(REP) + ["20260918_1100", "20260919_1100"])].copy()
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    f["v22fm"] = .10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2
    keys = []
    for cp, g in f.groupby("copy"):
        rel = released(ROOT / "data" / "replica" / cp / "raw" / "test.csv", REP[cp]) if cp in REP else \
            released(ROOT / "data" / "raw" / "test.csv", cp)
        for (cam, now) in g[["cam", "now"]].drop_duplicates().itertuples(index=False):
            if cam not in rel:
                continue
            s = rel[cam][rel[cam].index <= now]
            if len(s) < 6 or s.index[-1] != now:
                continue
            last, prev5, med3 = s.iloc[-1], s.iloc[-6:-1].median(), s.iloc[-3:].median()
            keys.append(dict(copy=cp, cam=cam, now=now, jump=last / max(prev5, 1e-9), fix=med3 / max(last, 1e-9),
                             level=prev5))
    K = pd.DataFrame(keys)
    f = f.merge(K, on=["copy", "cam", "now"], how="inner")
    f = f[f.level >= 10]
    f["glitch"] = (f.jump < 0.67) | (f.jump > 1.5)
    for col in ["v22fm", "tabpfn_v2", "chronos", "gbm", "ref"]:
        f[f"{col}_fix"] = np.where(f.glitch, f[col] * f.fix, f[col])
    src = f["copy"].map(lambda c: {"A": "11", "C": "11", "E": "11", "B": "12", "D": "12", "F": "12"}.get(c, c[6:8]))

    def sc(p, m):
        d = pd.DataFrame({"src": src, "copy": f["copy"], "e": (p - f.y).abs(), "r": (f.ref - f.y).abs()})[m]
        k = d.groupby(["src", "copy"])[["e", "r"]].sum()
        return round(float((k.e / k.r).groupby(level="src").mean().mean()), 3)

    g = f.glitch.values
    n_or = f.drop_duplicates(["copy", "cam", "now"])
    print(f"origins with level >= 10: {len(n_or)}, glitch origins: {int(n_or.glitch.sum())} ({n_or.glitch.mean():.1%})")
    print("score vs host reference (lower better)    glitch origins | normal origins | all")
    for col in ["v22fm", "tabpfn_v2", "chronos", "gbm"]:
        print(f"  {col:10s} raw  {sc(f[col], g):.3f} | {sc(f[col], ~g):.3f} | {sc(f[col], np.ones(len(f), bool)):.3f}"
              f"     with median fix {sc(f[col + '_fix'], g):.3f} | all {sc(f[col + '_fix'], np.ones(len(f), bool)):.3f}")
    print(f"  host reference itself, median fix on glitch origins: {sc(f['ref_fix'], g):.3f} (1.000 raw)")
    # how big is the glitch share of total forecast error?
    e = (f.v22fm - f.y).abs()
    print(f"glitch origins carry {e[g].sum() / e.sum():.1%} of v22fm forecast error on {g.mean():.1%} of rows")


if __name__ == "__main__":
    main()
