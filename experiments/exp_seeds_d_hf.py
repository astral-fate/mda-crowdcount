"""G61: more random seeds for the SATURDAY camera D hidden-future model (production = st.ens with SMALL: 3 LightGBM seeds
(num_leaves 7, min_data_in_leaf 20, lr 0.05, 300 rounds, l1 on log1p) + 1 CatBoost (MAE, depth 4, 600 iter), 50/50 in
log space; Saturday rows = data/preds/v27ms/gbm.csv). Single seeds differ by up to ~0.025 on rehearsals (G60), so the
3+1 average still carries seed noise; averaging more members removes it.
Same 4 camera D rehearsals and test windows as G12 / G16 / G60 (exp_d_specialist_hf.build). Per rehearsal: LightGBM
seeds 0-19 and CatBoost seeds 0-4 trained once; variants are averages of subsets:
  prod      LightGBM 0-2 + CatBoost 0 (the production seeds)
  draw3     mean score of 300 random 3-LightGBM + 1-CatBoost draws (what a typical production run scores)
  L10C3     LightGBM 0-9 + CatBoost 0-2
  L20C5     all 25 members
Bar (fixed before running): adopt L10C3 for Saturday if it beats draw3 by more than 0.001 on the mean AND on at least
3 of 4 rehearsals. prod vs L10C3 is printed for information (one draw, noisy).
  python experiments/exp_seeds_d_hf.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import train as T  # noqa: E402
from exp_d_specialist import REH  # noqa: E402
from exp_d_specialist_hf import build  # noqa: E402
from features import hidden_future_feats  # noqa: E402

NL, NC = 20, 5


def members(X, y, Xt):
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    cfg = T.SMALL
    L = []
    for sd in range(NL):
        prm = dict(T.PARAMS, **cfg["lgb"], seed=sd, bagging_seed=sd, feature_fraction_seed=sd)
        L.append(lgb.train(prm, lgb.Dataset(X, y), cfg["rounds"]).predict(Xt))
    C = []
    for sd in range(NC):
        c = CatBoostRegressor(loss_function="MAE", iterations=cfg["cat_iter"], learning_rate=0.05,
                              depth=cfg["cat_depth"], verbose=0, random_seed=sd)
        C.append(c.fit(X, y).predict(Xt))
    return np.array(L), np.array(C)


def main():
    rng = np.random.default_rng(0)
    rows, t0 = [], time.time()
    for name in REH:
        trn, tst, b, vis = build(name)
        f = hidden_future_feats(vis)
        L, C = members(trn[f], np.log1p(trn.y), tst[f])
        yv, den = b.y.values, np.abs(b.ref - b.y).sum()
        sc = lambda li, ci: np.abs(np.clip(np.expm1(0.5 * L[li].mean(0) + 0.5 * C[ci].mean(0)), 0, None) - yv).sum() / den
        draws = [sc(rng.choice(NL, 3, replace=False), [rng.integers(NC)]) for _ in range(300)]
        singles = [sc([i], [0]) for i in range(NL)]
        r = dict(rehearsal=name, prod=sc([0, 1, 2], [0]), draw3=np.mean(draws), draw3_sd=np.std(draws),
                 L10C3=sc(range(10), range(3)), L20C5=sc(range(NL), range(NC)),
                 single_lgb_min=min(singles), single_lgb_max=max(singles))
        rows.append(r)
        print(f"  {name:6s} " + " ".join(f"{k} {v:.4f}" for k, v in r.items() if k != "rehearsal") + f" ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows).set_index("rehearsal")
    R["L10C3_vs_draw3"] = R.L10C3 - R.draw3
    R["L10C3_vs_prod"] = R.L10C3 - R["prod"]
    R.to_csv(ROOT / "logs" / "seeds_d_hf.csv")
    print("\n" + R.round(4).to_string())
    d = R.L10C3_vs_draw3
    print(f"\nL10C3 vs typical 3+1 draw: mean {d.mean():+.4f}, better on {int((d < 0).sum())}/4; "
          f"vs production seeds: mean {R.L10C3_vs_prod.mean():+.4f}, better on {int((R.L10C3_vs_prod < 0).sum())}/4")
    print("PASS" if d.mean() < -0.001 and (d < 0).sum() >= 3 else "FAIL", "(bar: beats draw3 by > 0.001 on the mean and on >= 3/4)")


if __name__ == "__main__":
    main()
