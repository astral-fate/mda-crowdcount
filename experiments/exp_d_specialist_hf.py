"""SPIKE (throwaway): camera-D specialist for HIDDEN-FUTURE holes (D's next 15 minutes at each `now`), GBM, on the
same 4 rehearsals as exp_d_specialist.py. GBM alone is the current winner for D (G12); does adding same-week / nearby-day
features help it? All inputs are from rows <= now (the donor features come from other days, never the same day).

  base       production hidden_future_feats
  week       + same_week flag
  week3      week + same-week partner rows repeated 3x
  donor      + nearby-day D level at the target minute (don_x), its share (don_share), and its change now -> now+h
             (don_chg), medians over other recordings within 8 days that have D
  all        week3 + donor
  python experiments/exp_d_specialist_hf.py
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
from common import ALL_CAMS, plaza_profile  # noqa: E402
from exp_d_specialist import REH, TGT, day_of, partner, tables  # noqa: E402
from features import hidden_future_feats, hidden_future_rows  # noqa: E402


def donor_curves(W_all, rec, r, cands):
    """median over nearby other-day recordings with D of log D (c15) and its share, as minute-indexed series."""
    d = day_of(rec, r)
    xs, ss = [], []
    for o in cands:
        if o == r or day_of(rec, o) == d or abs((day_of(rec, o) - d).days) > 8 or TGT not in W_all[o]:
            continue
        W = W_all[o]
        dc = np.log1p(W[TGT].rolling(15, center=True, min_periods=3).mean())
        pl = np.log1p(W[[c for c in T.TRAIN_CAMS if c in W and c != TGT]].rolling(15, center=True, min_periods=3).mean()).mean(axis=1)
        xs.append(dc); ss.append(dc - pl)
    if not xs:
        return None, None
    return pd.concat(xs, axis=1).median(axis=1), pd.concat(ss, axis=1).median(axis=1)


def add_donor(df, W_all, rec, r, cands):
    x, s = donor_curves(W_all, rec, r, cands)
    if x is None:
        df["don_x"] = df["don_share"] = df["don_chg"] = np.nan
        return df
    tgt_t, now_t = df.tod.astype(int).values, df.now.astype(int).values
    df["don_x"] = x.reindex(tgt_t).values
    df["don_share"] = s.reindex(tgt_t).values
    df["don_chg"] = x.reindex(tgt_t).values - x.reindex(now_t).values
    return df


def build(name):
    raw, test_rec, copy = REH[name]
    W_tr, W_te, rec = tables(raw, test_rec)
    W_all = {**W_tr, test_rec: W_te}
    hidden_now = [c for c in ALL_CAMS if c not in W_te.columns or c == TGT]
    vis = [c for c in ALL_CAMS if c not in hidden_now]
    recs = [r for r in W_tr if TGT in W_tr[r].columns]
    prof = plaza_profile({r: W_tr[r] for r in W_tr})
    wd = T.weekday_of(rec, test_rec)
    trn = T.build_hf(W_all, rec, prof, recs, TGT, vis, step=2)
    part = partner(rec, test_rec, recs)
    trn["same_week"] = (trn.rec == part).astype("float32")
    trn = pd.concat([add_donor(g.copy(), W_all, rec, r, recs + [test_rec]) for r, g in trn.groupby("rec")], ignore_index=True)
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[(b["copy"] == copy) & (b.kind == "hidden-future") & (b.cam == TGT)]
    if name == "Fri18":
        b = b[b.hid.astype(str).str.contains(TGT)]
    b = b.dropna(subset=["y", "ref"]).drop_duplicates(["now", "h"])
    nows = sorted(b.now.astype(int).unique())
    Wt = W_te.drop(columns=[TGT], errors="ignore")
    tst = hidden_future_rows(Wt, TGT, vis, nows, prof, wd, with_target=False)
    tst["same_week"] = 1.0
    tst = add_donor(tst, W_all, rec, test_rec, recs)
    key = ["now", "h"]
    tst = tst.set_index(key).reindex(list(zip(b.now.astype(int), b.h.astype(int)))).reset_index()
    ok = tst[hidden_future_feats(vis)].notna().any(axis=1).values
    print(f"{name}: train rows {len(trn)} ({int(trn.same_week.sum())} same-week), test windows {len(nows)}, rows {int(ok.sum())}/{len(b)}", flush=True)
    return trn, tst[ok], b[ok], vis


def main():
    import lightgbm as lgb
    rows, t0 = [], time.time()
    for name in REH:
        trn, tst, b, vis = build(name)
        f = hidden_future_feats(vis)
        rep = np.r_[np.arange(len(trn)), np.repeat(np.where(trn.same_week.values == 1)[0], 2)]
        V = {"base": (f, np.arange(len(trn))), "week": (f + ["same_week"], np.arange(len(trn))),
             "week3": (f + ["same_week"], rep), "donor": (f + ["don_x", "don_share", "don_chg"], np.arange(len(trn))),
             "all": (f + ["same_week", "don_x", "don_share", "don_chg"], rep)}
        den = np.abs(b.ref - b.y).sum()
        for vname, (cols, ix) in V.items():
            ps = []
            for seed in (0, 1, 2):
                m = lgb.train(dict(T.PARAMS, seed=seed), lgb.Dataset(trn.iloc[ix][cols], np.log1p(trn.iloc[ix].y)), 400)
                ps.append(m.predict(tst[cols]))
            p = np.clip(np.expm1(np.mean(ps, axis=0)), 0, None)
            s = np.abs(p - b.y.values).sum() / den
            rows.append({"rehearsal": name, "variant": vname, "score": s})
            print(f"  {name:6s} {vname:6s} {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "d_specialist_hf.csv", index=False)
    P = R.pivot(index="variant", columns="rehearsal", values="score")
    P["mean"] = P.mean(axis=1)
    print("\n" + P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    main()
