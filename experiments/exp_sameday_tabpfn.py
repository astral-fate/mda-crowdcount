"""G50: SAME-DAY TabPFN forecaster (TabPFN in-context on the test day's own rows before the origin; same design as
G46, whose LightGBM version failed for lack of data). Original G46 notes follow.
G46: SAME-DAY forecaster (follows G44: on real forecast windows, information from the series' own day transfers,
cross-day patterns do not). For every evaluation origin t of a real test-day fold, a LightGBM is trained ONLY on that
day's own forecast rows whose target minute is <= t (all cameras), with the cross-day profile features (p_*) removed.
Rule-safe for forecast holes: nothing after t is used. Production target: log(y) - log(last value).
Scored on the bank's test-day fold rows (copies 20260918_1100 / 20260919_1100), alone and as fixed members:
  sameday alone | v22fm | v22fm with its GBM member (.10) -> sameday | v22fm .8 + sameday .2
Note: offline forecast rankings were unreliable for CROSS-DAY models (G44); a same-day model is the case the
hypothesis says should transfer, so a pass here earns one public test.
  python experiments/exp_sameday_forecaster.py
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
from exp_perday_median import regressor, predict  # noqa: E402
import cv2 as C  # noqa: E402
from features import FC_FEATS  # noqa: E402

FEATS = [f for f in FC_FEATS if not f.startswith("p_")]
PRM = dict(objective="l1", learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)


def main():
    rows = C.get_rows()
    m_tab = regressor("v2")
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    out = []
    t0 = time.time()
    for hold in rows["test_recs"]:
        d = rows["fc"][hold].copy()
        d["tgt_t"] = d.now + d.h
        g = b[(b["copy"] == hold) & (b.kind == "forecast")].dropna(subset=["y", "ref"])
        nows = sorted(g.now.unique())
        preds = []
        for t in nows:
            trn = d[(d.tgt_t <= t)]
            te = d[(d.now == t)]
            if len(trn) < 500 or te.empty:
                continue
            trn = trn.sample(min(len(trn), 6000), random_state=0)
            lp = predict(m_tab, trn[FEATS].values.astype("float32"), (np.log1p(trn.y) - trn.lref).values.astype("float32"),
                         te[FEATS].values.astype("float32"))
            preds.append(te[["cam", "now", "h"]].assign(sameday=np.expm1(te.lref.values + lp), hist=len(trn)))
        P = pd.concat(preds)
        gg = g.merge(P, on=["cam", "now", "h"])
        out.append(gg)
        print(f"  {hold}: {len(nows)} origins, {len(gg)} scored rows ({time.time() - t0:.0f}s)", flush=True)
    f = pd.concat(out, ignore_index=True)
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    R = {"sameday alone": f.sameday,
         "v22fm": .10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2,
         "v22fm gbm->sameday": .10 * f.sameday + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2,
         "v22fm .8 + sameday .2": .8 * (.10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2) + .2 * f.sameday,
         "v22fm zs-slot -> sameday": .10 * f.gbm + .125 * f.chronos + .375 * f.sameday + .40 * f.tabpfn_v2,
         "v22fm zs-slot -> half zs / half sameday": .10 * f.gbm + .125 * f.chronos + .1875 * zs3 + .1875 * f.sameday + .40 * f.tabpfn_v2,
         "cross-day gbm alone": f.gbm, "zero-shot mean": zs3}
    early = f.now < f.now.quantile(0.33)
    for k, p in R.items():
        res = []
        for name, m in (("all", np.ones(len(f), bool)), ("early third", early.values), ("later", ~early.values)):
            per = {}
            for cp, g in f[m].groupby("copy"):
                per[cp[4:8]] = (p[g.index] - g.y).abs().sum() / (g.ref - g.y).abs().sum()
            res.append(f"{name} {np.mean(list(per.values())):.3f} {dict((a, round(v, 3)) for a, v in per.items())}")
        print(f"{k:24s} " + " | ".join(res))
    f[["copy", "cam", "now", "h", "sameday"]].to_pickle(ROOT / "logs" / "sameday_tabpfn_bank.pkl")


if __name__ == "__main__":
    main()
