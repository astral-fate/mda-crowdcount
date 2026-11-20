"""G62: more random seeds for the MISSING GBM member (production st.ens SMALL: 3 LightGBM + 1 CatBoost, 50/50 in log
space, sqrt(ref+1) weights, same-day rows x3; it is .4 of the missing mix gbm .4 / TabPFN-latest .4 / Chronos .2).
Same idea as G61 (pure seed-noise reduction). Frames = experiments/exp_missing_v2.py cache (test-day folds 18 / 19 Sep,
4 eval rounds each, ~40 realistic eval gaps per round). Per round: LightGBM seeds 0-19 + CatBoost 0-4 trained once.
  prod   LightGBM 0-2 + CatBoost 0;   draw3  mean of 300 random 3+1 draws;   L10C3  LightGBM 0-9 + CatBoost 0-2
Bar (fixed before running): L10C3 beats draw3 by > 0.001 (GBM member score) on the total AND on most of the 8 rounds.
  python experiments/exp_seeds_missing.py
"""
import pickle, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import lightgbm as lgb  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
import train as T  # noqa: E402
from features import MS_FEATS_V2  # noqa: E402

CACHE, NL, NC = ROOT / "data" / "cache", 20, 5


def main():
    others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
    frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
    P, cfg, rng = dict(T.PARAMS, **T.SMALL["lgb"]), T.SMALL, np.random.default_rng(0)
    rows, t0 = [], time.time()
    for (hold, k), fr in frames.items():
        ev, sd = fr["ev"], fr["sd"]
        others = pd.concat([o for r, o in others_by.items() if r != hold], ignore_index=True)
        d = pd.concat([others, sd], ignore_index=True)
        w = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        X, y, Xt = d[MS_FEATS_V2], np.log1p(d.y) - d.lref, ev[MS_FEATS_V2]
        L = np.array([lgb.train(dict(P, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(X, y, weight=w),
                                cfg["rounds"]).predict(Xt) for s in range(NL)])
        C = np.array([CatBoostRegressor(loss_function="MAE", iterations=cfg["cat_iter"], learning_rate=0.05, depth=cfg["cat_depth"],
                                        verbose=0, random_seed=s).fit(X, y, sample_weight=w).predict(Xt) for s in range(NC)])
        yv, lref = ev.y.values, ev.lref.values
        e = lambda li, ci: np.abs(np.expm1(lref + 0.5 * L[li].mean(0) + 0.5 * C[ci].mean(0)) - yv).sum()  # noqa: E731
        r = dict(hold=hold, k=k, ref=np.abs(ev.ref.values - yv).sum(), prod=e([0, 1, 2], [0]),
                 draw3=np.mean([e(rng.choice(NL, 3, replace=False), [rng.integers(NC)]) for _ in range(300)]),
                 L10C3=e(range(10), range(3)), L20C5=e(range(NL), range(NC)))
        rows.append(r)
        print(f"  {hold} round {k}: " + " ".join(f"{v} {r[v] / r['ref']:.4f}" for v in ("prod", "draw3", "L10C3", "L20C5"))
              + f" ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "seeds_missing.csv", index=False)
    tot = {v: R[v].sum() / R.ref.sum() for v in ("prod", "draw3", "L10C3", "L20C5")}
    better = int((R.L10C3 < R.draw3).sum())
    print("\nTOTAL " + " ".join(f"{v} {s:.4f}" for v, s in tot.items()))
    for h, g in R.groupby("hold"):
        print(f"  fold {h}: " + " ".join(f"{v} {g[v].sum() / g.ref.sum():.4f}" for v in ("prod", "draw3", "L10C3", "L20C5")))
    dlt = tot["L10C3"] - tot["draw3"]
    print(f"L10C3 vs draw3 {dlt:+.4f}, better in {better}/{len(R)} rounds; vs prod {tot['L10C3'] - tot['prod']:+.4f}")
    print("PASS" if dlt < -0.001 and better > len(R) / 2 else "FAIL", "(bar: > 0.001 better on the total and in most rounds)")


if __name__ == "__main__":
    main()
