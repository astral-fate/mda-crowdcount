"""SPIKE: SAME-WEEK PARTNER hidden context (G27). Friday 18 Sep's hidden B/G may follow Saturday 19 Sep's own B/G
relation (the nearest other day where B/G are visible) better than the all-days pool.
  prod     production context (all days)            partner  partner day's rows only
  up3      all days + partner rows x3                mix50    0.5 prod + 0.5 partner (log space)
  python experiments/exp_partner_hidden.py [v2|latest] [A E D Sat19]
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
from exp_pooled_hidden import TGTS, REH, build  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402


def partner_of(test_rec, recs):
    d0 = pd.Timestamp(F.DAYINFO[test_rec][0])
    opts = [(abs((pd.Timestamp(F.DAYINFO[r][0]) - d0).days), r) for r in recs
            if pd.Timestamp(F.DAYINFO[r][0]) != d0]
    return min(opts)[1]


def main(ver="v2", names=("A", "E", "D", "Sat19")):
    import torch
    m = regressor(ver)
    rows, t0 = [], time.time()
    for name in names:
        prod, _, _, b, vis = build(name)
        test_rec = REH[name][1]
        f = hidden_feats(vis)
        for tgt in TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            pr = partner_of(test_rec, trn.rec.unique())
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            sc = lambda lp: np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
            fit = lambda d: predict(m, d[f].values.astype("float32"), np.log1p(d.y.values).astype("float32"), Xte)
            P = trn[trn.rec == pr]
            res = {"prod": fit(trn), "partner": fit(P), "up3": fit(pd.concat([trn, P, P]))}
            res["mix50"] = 0.5 * res["prod"] + 0.5 * res["partner"]
            for k, lp in res.items():
                s = sc(lp)
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s, partner=pr))
                print(f"  {name:5s} {tgt} {k:8s} {s:.4f}  partner {pr} ({len(P)} rows) {time.time() - t0:.0f}s", flush=True)
            torch.cuda.empty_cache()
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / f"partner_hidden_{ver}.csv", index=False)
    Pv = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    Pv["mean"] = Pv.mean(axis=1)
    print("\n" + Pv.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "v2", tuple(a[1:]) or ("A", "E", "D", "Sat19"))
