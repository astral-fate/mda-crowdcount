"""SPIKE: SAME-WEEKDAY up-weighting for camera D hidden (G28, follows G27). Saturday 19 Sep's camera D is the
private board's hidden camera. Context = all days + same-weekday days x2 or x3 extra, vs production.
Rehearsals: B, F = Sat 09-12 with D hidden (the ones that matter), C = Fri 09-11, Fri18 = real Friday fold.
  python experiments/exp_weekday_d.py [v2|latest]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import features as F  # noqa: E402
from features import hidden_feats  # noqa: E402
import exp_pooled_hidden as EP  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402

EP.TGTS = ["cam_D"]
EP.REH = {"B": (ROOT / "data" / "replica" / "B" / "raw", "20260912_1100", "B"),
          "F": (ROOT / "data" / "replica" / "F" / "raw", "20260912_1100", "F"),
          "C": (ROOT / "data" / "replica" / "C" / "raw", "20260911_1100", "C"),
          "Fri18": (ROOT / "data" / "raw", "20260918_1100", "20260918_1100")}


def main(ver="v2"):
    import torch
    if ver == "both":
        return both()
    m = regressor(ver)
    rows, t0 = [], time.time()
    for name in EP.REH:
        prod, _, _, b, vis = EP.build(name)
        test_rec = EP.REH[name][1]
        wd = F.DAYINFO[test_rec][1]
        f = hidden_feats(vis)
        bt = b[b.cam == "cam_D"].set_index("tod")
        den = np.abs(bt.ref - bt.y).sum()
        trn, tst = prod["cam_D"]
        Xte = tst.reindex(bt.index)[f].values.astype("float32")
        sc = lambda lp: np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
        fit = lambda d: predict(m, d[f].values.astype("float32"), np.log1p(d.y.values).astype("float32"), Xte)
        same = trn[trn.rec.map(lambda r: F.DAYINFO[r][1]) == wd]
        res = {"prod": fit(trn), "wd_x2": fit(pd.concat([trn, same])), "wd_x3": fit(pd.concat([trn, same, same])),
               "wd_only": fit(same)}
        for k, lp in res.items():
            s = sc(lp)
            rows.append(dict(rehearsal=name, variant=k, score=s))
            print(f"  {name:5s} {wd} {k:8s} {s:.4f}  (same-weekday rows {len(same)} of {len(trn)}, {time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / f"weekday_d_{ver}.csv", index=False)
    P = R.pivot_table(index="variant", columns="rehearsal", values="score")
    P["sat_mean"] = P[["B", "F"]].mean(axis=1)
    print("\n" + P.round(3).sort_values("sat_mean").to_string())


def both(seeds=(0, 1, 2)):
    import torch
    rows = []
    for name in EP.REH:
        prod, _, _, b, vis = EP.build(name)
        wd = F.DAYINFO[EP.REH[name][1]][1]
        f = hidden_feats(vis)
        bt = b[b.cam == "cam_D"].set_index("tod")
        den = np.abs(bt.ref - bt.y).sum()
        trn, tst = prod["cam_D"]
        Xte = tst.reindex(bt.index)[f].values.astype("float32")
        same = trn[trn.rec.map(lambda r: F.DAYINFO[r][1]) == wd]
        ctx = {"prod": trn, "wd_x3": pd.concat([trn, same, same])}
        for seed in seeds:
            ms = {"v2": regressor("v2", seed), "latest": regressor("latest", seed)}
            for k, d in ctx.items():
                ps = [np.clip(np.expm1(predict(m, d[f].values.astype("float32"), np.log1p(d.y.values).astype("float32"),
                                                Xte, seed=seed)), 0, None) for m in ms.values()]
                pr = 0.5 * ps[0] + 0.5 * ps[1]          # production blend: v2 .5 / latest .5 in count space
                s = np.abs(pr - bt.y.values).sum() / den
                rows.append(dict(rehearsal=name, variant=k, seed=seed, score=s))
                print(f"  {name:5s} seed {seed} {k:8s} {s:.4f}", flush=True)
        torch.cuda.empty_cache()
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "weekday_d_seeds.csv", index=False)
    W = R.pivot_table(index=["rehearsal", "seed"], columns="variant", values="score")
    W["delta"] = W.wd_x3 - W["prod"]
    print(W.round(4).to_string())
    print("Saturday 09-12 (masks B, F = ONE source day): mean delta", round(W.loc[["B", "F"], "delta"].mean(), 4),
          "| seeds improved", int((W.loc[["B", "F"], "delta"] < 0).sum()), "of", len(W.loc[["B", "F"]]))
    print("Friday controls (C, Fri18): mean delta", round(W.loc[["C", "Fri18"], "delta"].mean(), 4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2")
