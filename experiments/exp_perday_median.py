"""SPIKE (throwaway): PER-DAY hidden models + cross-day MEDIAN (G25).

Friday hidden B/G: the test day's level of the hidden camera is unobservable (no released B/G rows on 09-18), and the
B-vs-others relation shifts from day to day (same-day fit 0.55 vs other-day transfer 0.87). Production pools all days
into one context and effectively predicts a mean relation. Here each training day gets its OWN TabPFN context (that
day's rows only, production features), the test day is predicted once per day, and the per-minute MEDIAN across days
is the MAE-optimal answer under "we do not know which day's relation holds today".
Variants (per target camera, score = MAE / reference MAE on bank_v2 truth rows):
  prod      production context (all days pooled)                 pd_med   median over days of the per-day predictions
  pd_mean   mean (log space)                                      pd_trim  20% trimmed mean
  mix50     0.5 prod + 0.5 pd_med                                 fri_med  median over Friday days only (Friday rehearsals)
  python experiments/exp_perday_median.py [v2|latest] [A E D Sat19]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
from features import hidden_feats  # noqa: E402
from exp_pooled_hidden import TGTS, build  # noqa: E402
import features as F  # noqa: E402


def regressor(ver, seed=0):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    if ver == "v2":
        return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", ignore_pretraining_limits=True,
                                                          random_state=seed)
    return TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=seed)


def predict(m, Xtr, ytr, Xte, cap=10000, seed=0):
    if len(Xtr) > cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m.fit(Xtr, ytr)
    return np.concatenate([np.asarray(m.predict(Xte[j:j + 1000], output_type="median")) for j in range(0, len(Xte), 1000)])


def main(ver="v2", names=("A", "E", "D", "Sat19")):
    import torch
    m = regressor(ver)
    rows, t0 = [], time.time()
    for name in names:
        prod, _, _, b, vis = build(name)
        f = hidden_feats(vis)
        for tgt in TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            sc = lambda lp: np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
            lp_prod = predict(m, trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32"), Xte)
            per_day, fri = [], []
            for r, d in trn.groupby("rec"):
                if len(d) < 100:
                    continue
                lp = predict(m, d[f].values.astype("float32"), np.log1p(d.y.values).astype("float32"), Xte)
                per_day.append(lp)
                if F.DAYINFO.get(r, ("", ""))[1] == "Fri":
                    fri.append(lp)
            P = np.vstack(per_day)
            res = {"prod": lp_prod, "pd_med": np.median(P, axis=0), "pd_mean": P.mean(axis=0),
                   "pd_trim": trim_mean(P, 0.2, axis=0), "mix50": 0.5 * lp_prod + 0.5 * np.median(P, axis=0)}
            if len(fri) >= 2:
                res["fri_med"] = np.median(np.vstack(fri), axis=0)
            for k, lp in res.items():
                s = sc(lp)
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
                print(f"  {name:5s} {tgt} {k:8s} {s:.4f}  (days {len(per_day)}, fri {len(fri)}, {time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / f"perday_median_{ver}.csv", index=False)
    P = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    print("\n" + P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "v2", tuple(a[1:]) or ("A", "E", "D", "Sat19"))
