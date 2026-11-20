"""G45: six TabPFN generations as the MISSING-kind TabPFN member (production uses tabpfn 'latest' = v3.5 at weight .4).
Frames = experiments/exp_missing_v2.py (test-day folds 18/19 Sep, 4 eval rounds each; ~40 realistic eval gaps per
round). Context exactly as production stage_tabpfn: 8000 same-day simulated-gap rows + 2000 other-day rows,
MS_FEATS_V2, target = log correction of the linear interpolation. GBM member = LightGBM SMALL as in exp_missing_v2.
Pre-registered comparison: gbm .5 + latest .5  vs  gbm .5 + equal-mean-of-6 .5  (and the TabPFN members alone).
Bar: > 0.01 better and better in most of the 8 rounds. Missing is the kind where offline matched public (0.707 vs 0.696).
  MDA_GPU=local python experiments/exp_missing_generations.py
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
import train as T  # noqa: E402
from features import MS_FEATS_V2  # noqa: E402
from exp_tabpfn_generations import make, GENS  # noqa: E402
from exp_perday_median import predict  # noqa: E402

CACHE = ROOT / "data" / "cache"


def main():
    import torch
    others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
    frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
    models = {g: make(g) for g in GENS}
    P = dict(T.PARAMS, **T.SMALL["lgb"])
    rows, t0 = [], time.time()
    for (hold, k), fr in frames.items():
        ev, sd = fr["ev"], fr["sd"]
        others = pd.concat([o for r, o in others_by.items() if r != hold], ignore_index=True)
        ctx = pd.concat([sd.sample(min(8000, len(sd)), random_state=0), others.sample(min(2000, len(others)), random_state=0)])
        Xtr, ytr = ctx[MS_FEATS_V2].values.astype("float32"), (np.log1p(ctx.y) - ctx.lref).values.astype("float32")
        Xte = ev[MS_FEATS_V2].values.astype("float32")
        tab = {}
        for g, m in models.items():
            tab[g] = np.expm1(ev.lref.values + predict(m, Xtr, ytr, Xte))
            torch.cuda.empty_cache()
        d = pd.concat([others, sd], ignore_index=True)
        wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        gb = np.mean([lgb.train(dict(P, seed=s, bagging_seed=s, feature_fraction_seed=s),
                                lgb.Dataset(d[MS_FEATS_V2], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
                      .predict(ev[MS_FEATS_V2]) for s in (0, 1, 2)], 0)
        gbm = np.expm1(ev.lref.values + gb)
        eq = np.mean([tab[g] for g in GENS], 0)
        cand = {"latest alone": tab["auto"], "equal6 alone": eq, "gbm .5 + latest .5": 0.5 * gbm + 0.5 * tab["auto"],
                "gbm .5 + equal6 .5": 0.5 * gbm + 0.5 * eq, **{f"{g} alone": tab[g] for g in GENS if g != "auto"}}
        r = np.abs(ev.ref.values - ev.y.values).sum()
        for name, p in cand.items():
            rows.append(dict(hold=hold, k=k, variant=name, e=np.abs(p - ev.y.values).sum(), r=r))
        R = pd.DataFrame(rows)
        cur = R.groupby("variant")[["e", "r"]].sum()
        print(f"  {hold} round {k}: " + " | ".join(f"{v} {cur.loc[v, 'e'] / cur.loc[v, 'r']:.4f}" for v in
              ["gbm .5 + latest .5", "gbm .5 + equal6 .5", "latest alone", "equal6 alone"]) + f" ({time.time() - t0:.0f}s)",
              flush=True)
    R.to_csv(ROOT / "logs" / "missing_generations.csv", index=False)
    tot = R.groupby("variant")[["e", "r"]].sum()
    per = R.assign(s=R.e / R.r).pivot_table(index=["hold", "k"], columns="variant", values="s")
    print("\nFINAL (sum|err| / sum|ref err| over all rounds):")
    for v in (tot.e / tot.r).sort_values().index:
        print(f"  {v:22s} {tot.loc[v, 'e'] / tot.loc[v, 'r']:.4f}")
    print("rounds where gbm+equal6 beats gbm+latest:", int((per["gbm .5 + equal6 .5"] < per["gbm .5 + latest .5"]).sum()),
          "of", len(per))


if __name__ == "__main__":
    main()
