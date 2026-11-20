"""Adversarial validation (Kaggle technique for 'CV disagrees with the board'): train a classifier to tell REAL test
inputs from our VALIDATION inputs; AUC ~0.5 = indistinguishable, AUC near 1 = validation does not look like the test.
Feature importances name what differs. Two checks:
  forecast: production forecast feature rows at the 22 real origins vs forecast rows of the bank's origins
            (test-day folds + replica copies, rebuilt from their released tables with the same masking)
  hidden:   production hidden feature rows of the real Friday (B, G) / Saturday (D) vs the rehearsal copies
  python experiments/exp_adversarial.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import lightgbm as lgb  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import train as T  # noqa: E402
from common import load, wide, plaza_profile  # noqa: E402
from features import FC_FEATS, forecast_rows  # noqa: E402
from exp_fc_origin_gap import REP  # noqa: E402


def adv(A, B, feats, label):
    X = pd.concat([A[feats], B[feats]], ignore_index=True).astype(float)
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    oof = np.zeros(len(y)); imp = pd.Series(0.0, index=feats)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, verbose=-1,
                           is_unbalance=True), lgb.Dataset(X.iloc[tr], y[tr]), 200)
        oof[te] = m.predict(X.iloc[te]); imp += pd.Series(m.feature_importance("gain"), index=feats)
    auc = roc_auc_score(y, oof)
    print(f"\n{label}: real {len(A)} rows vs validation {len(B)} rows -> AUC {auc:.3f}")
    print("top features separating them:", (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict())
    return auc, imp


def fc_rows_for(W, rec, prof, rid, nows, cams):
    T.weekday_of(rec, rid)
    out = []
    for now in nows:
        Wn = W.copy(); Wn.loc[Wn.index > now, :] = np.nan
        d = forecast_rows(Wn, [int(now)], [c for c in cams if c in W.columns], prof, rid, with_target=False)
        out.append(d[d.h == 1])                       # one row per origin x camera (features do not depend on h)
    return pd.concat(out)


def main():
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    feats = [f for f in FC_FEATS if f not in ("h", "tod", "p_tgt", "p_d", "p_d10", "n_pr_until")]
    real = pd.concat([fc_rows_for(W_te[r], rec, prof, r, sorted(te[(te.kind == "forecast") & (te.recording == r)]
                      .now_minute_of_day.unique()), list(W_te[r].columns)) for r in W_te])
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    bf = b[(b.kind == "forecast")].drop_duplicates(["copy", "cam", "now"])
    val = []
    for cp, g in bf.groupby("copy"):
        if cp in REP:
            rt = pd.read_csv(ROOT / "data" / "replica" / cp / "raw" / "test.csv")
            rr = pd.read_csv(ROOT / "data" / "replica" / cp / "raw" / "recordings.csv")
            W = wide(rt[rt.id.isna() & (rt.recording == REP[cp])], rr)[REP[cp]]
            val.append(fc_rows_for(W, rr, prof, REP[cp], sorted(g.now.unique()), list(g.cam.unique())))
        elif cp in W_te:
            val.append(fc_rows_for(W_te[cp], rec, prof, cp, sorted(g.now.unique()), list(g.cam.unique())))
    val = pd.concat(val)
    adv(real, val, feats, "FORECAST origins (real 22 nows vs bank origins)")
    # control: real Friday vs real Saturday should also be distinguishable only by weekday-ish features
    trn = T.build_forecast(W_tr, rec, prof, list(W_tr))
    trn = trn[trn.h == 1]; trn = trn.sample(min(20000, len(trn)), random_state=0)
    adv(real, trn, feats, "FORECAST origins (real 22 nows vs TRAINING rows)")


if __name__ == "__main__":
    main()


def no_clock():
    """same check without any feature that encodes the clock (prayer timers, profile), and the key distributions."""
    import exp_adversarial as X
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    clock = {"h", "tod", "p_tgt", "p_d", "p_d10", "p_d30", "p_now", "n_pr_until", "n_pr_since"} | {f for f in FC_FEATS if f.startswith("pr_")}
    feats = [f for f in FC_FEATS if f not in clock]
    real = pd.concat([fc_rows_for(W_te[r], rec, prof, r, sorted(te[(te.kind == "forecast") & (te.recording == r)]
                      .now_minute_of_day.unique()), list(W_te[r].columns)) for r in W_te])
    trn = T.build_forecast(W_tr, rec, prof, list(W_tr)); trn = trn[trn.h == 1]
    auc, imp = adv(real, trn, feats, "NO-CLOCK: real origins vs training rows")
    for f in ["o_tr15", "o_tr5", "tr15", "tr5", "m60"]:
        if f in real:
            print(f"  {f:7s} real p10/50/90 {real[f].quantile([.1,.5,.9]).round(3).tolist()}  train {trn[f].quantile([.1,.5,.9]).round(3).tolist()}")


def reweighted_bank():
    """importance-weight bank origins by the classifier odds p(real)/p(bank) (no-clock features, out-of-fold), then
    re-score forecast recipes and compare with the SIX public real-hole forecast readings."""
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    clock = {"h", "tod", "p_tgt", "p_d", "p_d10", "p_d30", "p_now", "n_pr_until", "n_pr_since"} | {f for f in FC_FEATS if f.startswith("pr_")}
    feats = [f for f in FC_FEATS if f not in clock]
    real = pd.concat([fc_rows_for(W_te[r], rec, prof, r, sorted(te[(te.kind == "forecast") & (te.recording == r)]
                      .now_minute_of_day.unique()), list(W_te[r].columns)) for r in W_te])
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    bf = b[(b.kind == "forecast") & ~b["copy"].str.startswith("S")]
    val = []
    for cp, g in bf.drop_duplicates(["copy", "cam", "now"]).groupby("copy"):
        if cp in REP:
            rt = pd.read_csv(ROOT / "data" / "replica" / cp / "raw" / "test.csv")
            rr = pd.read_csv(ROOT / "data" / "replica" / cp / "raw" / "recordings.csv")
            W = wide(rt[rt.id.isna() & (rt.recording == REP[cp])], rr)[REP[cp]]
            d = fc_rows_for(W, rr, prof, REP[cp], sorted(g.now.unique()), list(g.cam.unique()))
        else:
            d = fc_rows_for(W_te[cp], rec, prof, cp, sorted(g.now.unique()), list(g.cam.unique()))
        val.append(d.assign(copy=cp))
    val = pd.concat(val, ignore_index=True)
    X = pd.concat([real[feats], val[feats]], ignore_index=True).astype(float)
    y = np.r_[np.ones(len(real)), np.zeros(len(val))]
    oof = np.zeros(len(y))
    for trn_i, te_i in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=7, min_data_in_leaf=30, verbose=-1,
                           is_unbalance=True), lgb.Dataset(X.iloc[trn_i], y[trn_i]), 150)
        oof[te_i] = m.predict(X.iloc[te_i])
    pv = np.clip(oof[len(real):], 0.01, 0.99)
    val["w"] = np.clip(pv / (1 - pv), 0, np.quantile(pv / (1 - pv), 0.99))
    val = val.rename(columns={"now": "now"})[["copy", "cam", "now", "w"]]
    f = bf.merge(val, on=["copy", "cam", "now"])
    print(f"effective sample size of weighted origins: {f.drop_duplicates(['copy','cam','now']).w.sum()**2 / (f.drop_duplicates(['copy','cam','now']).w**2).sum():.0f} of {len(val)}")
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    R = {"v22fm (.10/.125/.375/.40)": (.10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2, 0.716),
         "v28_23d (.15/.09/.26/.50)": (.15 * f.gbm + .09 * f.chronos + .26 * zs3 + .50 * f.tabpfn_v2, 0.716),
         "v10 (.10/.50/0/.40)": (.10 * f.gbm + .50 * f.chronos + .40 * f.tabpfn_v2, 0.736),
         "TabPFN-heavy (.10/.20/0/.70)": (.10 * f.gbm + .20 * f.chronos + .70 * f.tabpfn_v2, 0.760),
         "v23c (.05/.1625/.4875/.30)": (.05 * f.gbm + .1625 * f.chronos + .4875 * zs3 + .30 * f.tabpfn_v2, 0.764),
         "TabPFN alone": (f.tabpfn_v2, 0.82), "zero-shot mean alone": (zs3, 1.04)}
    rows = []
    for k, (p, pub) in R.items():
        e, r = (p - f.y).abs(), (f.ref - f.y).abs()
        rows.append(dict(recipe=k, public=pub, bank=round(e.sum() / r.sum(), 3),
                         weighted=round((f.w * e).sum() / (f.w * r).sum(), 3)))
    T_ = pd.DataFrame(rows).set_index("recipe")
    print(T_.to_string())
    print("rank correlation with public: bank", round(T_.bank.rank().corr(T_.public.rank(), method="spearman"), 2),
          "| weighted", round(T_.weighted.rank().corr(T_.public.rank(), method="spearman"), 2))
