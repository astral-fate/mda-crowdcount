"""G40: DAY-RESIDUAL TRANSFER for hidden cameras (IEEE TrafficFlowBench state_v3 idea: a correction fitted on the
scored day's own observed cells, label-free). Hidden holes may use the whole released table, so this is rule-safe.

On the test day every visible camera X (A-H, i.e. cameras with training days) is predicted 'as if hidden' from the
other visible cameras with the production hidden model (TabPFN v2, other days only). Its log residual
r_X(t) = log1p(y_X) - log1p(pred_X) shows how the model misreads THIS day. The day residual curve r(t) = median over X
of the 15-min rolling median of r_X; the hidden target's production prediction is corrected by exp(lam * r(t)).
Pre-registered candidate: lam = 0.5, all visible cameras ("all"). Reported for information: lam = 1, and the 2
cameras most correlated with the target on training days ("top2").
Modes:  BG -> targets B, G on rehearsals A, E (Fri 09-11), D (Sat 09-12), Sat19 (real Saturday fold)
        D  -> target D on rehearsals B, F (Sat 09-12), C (Fri 09-11), Fri18 (real Friday fold)
  python experiments/exp_hidden_residual_transfer.py BG|D
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import train as T  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402
from common import TRAIN_CAMS, plaza_profile  # noqa: E402
import exp_pooled_hidden as EP  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402
from exp_d_specialist import tables  # noqa: E402

GRID = np.arange(660, 1275)
MODES = {
    "BG": (["cam_B", "cam_G"], dict(EP.REH)),
    "D": (["cam_D"], {"B": (ROOT / "data" / "replica" / "B" / "raw", "20260912_1100", "B"),
                      "F": (ROOT / "data" / "replica" / "F" / "raw", "20260912_1100", "F"),
                      "C": (ROOT / "data" / "replica" / "C" / "raw", "20260911_1100", "C"),
                      "Fri18": (ROOT / "data" / "raw", "20260918_1100", "20260918_1100")}),
}


def fit_pred(m, trn, f, Xte):
    return predict(m, trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32"), Xte)


def day_residuals(m, W_tr, W_te, rec, prof, wd, vis, test_rec):
    """log residual curve on GRID for every visible training camera, predicted as if hidden."""
    W_all = {**W_tr, test_rec: W_te}
    out = {}
    for X in [c for c in vis if c in TRAIN_CAMS]:
        vx = [v for v in vis if v != X]
        recs = [r for r in W_tr if X in W_tr[r].columns]
        trn = T.build_hidden(W_all, rec, prof, recs, X, vx)
        te_ = hidden_rows(W_te, X, vx, prof, wd, with_target=True)
        te_ = te_[te_.y.notna()]
        f = hidden_feats(vx)
        lp = fit_pred(m, trn, f, te_[f].values.astype("float32"))
        r = pd.Series(np.log1p(te_.y.values) - lp, index=te_.index).reindex(GRID)
        out[X] = r.rolling(15, center=True, min_periods=5).median().interpolate(limit_direction="both")
    return pd.DataFrame(out)


def corr_to_target(W_tr, tgt, cams):
    c = {}
    for X in cams:
        vals = []
        for w in W_tr.values():
            if tgt in w.columns and X in w.columns:
                d = np.log1p(w[[tgt, X]].dropna())
                if len(d) > 60 and d[tgt].std() > 0 and d[X].std() > 0:
                    vals.append(np.corrcoef(d[tgt], d[X])[0, 1])
        c[X] = float(np.mean(vals)) if vals else -1.0
    return pd.Series(c).sort_values(ascending=False)


def main(mode="BG"):
    import torch
    tgts, reh = MODES[mode]
    EP.TGTS, EP.REH = tgts, reh
    m2, ml = regressor("v2"), regressor("latest")
    rows, t0 = [], time.time()
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        raw, test_rec, _ = reh[name]
        W_tr, W_te, rec = tables(raw, test_rec)
        W_te = W_te.drop(columns=[c for c in tgts if c in W_te.columns])
        prof = plaza_profile({r: W_tr[r] for r in W_tr})
        wd = T.weekday_of(rec, test_rec)
        R = day_residuals(m2, W_tr, W_te, rec, prof, wd, vis, test_rec)
        f = hidden_feats(vis)
        for tgt in tgts:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            sc = lambda p: float(np.abs(np.asarray(p) - bt.y.values).sum() / den)
            trn, tst = prod[tgt]
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            prodp = 0.5 * np.clip(np.expm1(fit_pred(m2, trn, f, Xte)), 0, None) + \
                0.5 * np.clip(np.expm1(fit_pred(ml, trn, f, Xte)), 0, None)
            top2 = [c for c in corr_to_target(W_tr, tgt, list(R.columns)).index[:2]]
            curves = {"all": R.median(axis=1), "top2": R[top2].median(axis=1)}
            res = {"prod": sc(prodp)}
            for cname, cur in curves.items():
                for lam in (0.5, 1.0):
                    res[f"{cname}_l{lam}"] = sc(prodp * np.exp(lam * cur.reindex(bt.index).fillna(0).values))
            for k, s in res.items():
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
            print(f"  {name:5s} {tgt} " + " ".join(f"{k} {s:.3f}" for k, s in res.items()) +
                  f" | top2 {top2} | resid cams {list(R.columns)} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
        Rr = pd.DataFrame(rows)
        Rr.to_csv(ROOT / "logs" / f"hidden_residual_{mode}.csv", index=False)
    P = Rr.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    P["wins"] = P.drop(columns="mean").lt(P.drop(columns="mean").loc["prod"], axis=1).sum(axis=1)
    print(P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "BG")
