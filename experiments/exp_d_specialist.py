"""SPIKE (throwaway): a camera-D specialist for the HIDDEN holes, judged on the 4 rehearsals where D is hidden and the
answer is known (Fri-18 fold with D hidden; copies B, F = Saturday 12 Sep with D hidden; copy C = Friday 11 Sep).
The final board (Saturday 19) hides D all day, so this is half of the final score's hidden + hidden-future part.

Variants of the TabPFN / GBM context (same rows as production, built with the pipeline's own functions):
  base    production features (hidden_feats), all training recordings with D visible
  week    + same_week flag: 1 for rows of the nearest-day recording (the test day's same-week partner) and test rows
  week3   week + those partner rows repeated 3x
  donor   + "nearby days" features: at the same minute on other recordings within 8 days that have D, the median of
            log D (smoothed) and of log D - plaza mean (D's share), and how many such recordings
  all     week3 + donor
Scored as MAE / host-reference MAE on the bank_v2 rows of each rehearsal (same truth and reference as the baselines).
  python experiments/exp_d_specialist.py [v2|latest|gbm ...]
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
from common import ALL_CAMS, plaza_profile, wide  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402

TGT = "cam_D"
REH = {  # name -> (raw folder, test recording, bank copy)
    "Fri18": (ROOT / "data" / "raw", "20260918_1100", "20260918_1100"),
    "B": (ROOT / "data" / "replica" / "B" / "raw", "20260912_1100", "B"),
    "C": (ROOT / "data" / "replica" / "C" / "raw", "20260911_1100", "C"),
    "F": (ROOT / "data" / "replica" / "F" / "raw", "20260912_1100", "F"),
}


def tables(raw, test_rec):
    tr, te, rec = (pd.read_csv(raw / f) for f in ("train.csv", "test.csv", "recordings.csv"))
    W_tr = wide(tr[tr.recording != test_rec], rec)
    rel = te[te.id.isna() & (te.recording == test_rec)]
    if rel.empty:  # Fri18 fold: the real test day's released rows live in test.csv of the real raw folder
        rel = te[te.id.isna() & (te.recording == test_rec)]
    W_te = wide(rel, rec)[test_rec]
    other_test = te[te.id.isna() & (te.recording != test_rec)]
    for r, w in wide(other_test, rec).items():  # the other real test day is a training recording too
        W_tr.setdefault(r, w)
    return W_tr, W_te, rec


def day_of(rec, r):
    return pd.Timestamp(rec.set_index("recording").at[r, "day"])


def partner(rec, r, cands):
    """the nearest other-day recording with D (same-week partner)."""
    d = day_of(rec, r)
    opts = [(abs((day_of(rec, o) - d).days), o) for o in cands if o != r and day_of(rec, o) != d]
    return min(opts)[1] if opts else None


def donor_feats(W_all, rec, r, idx, cands):
    """median over other-day recordings within 8 days (with D) of log D (c15) and log D - plaza c15, at each minute."""
    d = day_of(rec, r)
    xs, ss = [], []
    for o in cands:
        if o == r or day_of(rec, o) == d or abs((day_of(rec, o) - d).days) > 8 or TGT not in W_all[o]:
            continue
        W = W_all[o]
        dc = np.log1p(W[TGT].rolling(15, center=True, min_periods=3).mean())
        pl = np.log1p(W[[c for c in T.TRAIN_CAMS if c in W and c != TGT]].rolling(15, center=True, min_periods=3).mean()).mean(axis=1)
        xs.append(dc.reindex(idx)); ss.append((dc - pl).reindex(idx))
    if not xs:
        return pd.DataFrame({"don_x": np.nan, "don_share": np.nan, "don_n": 0}, index=idx)
    X, S = pd.concat(xs, axis=1), pd.concat(ss, axis=1)
    return pd.DataFrame({"don_x": X.median(axis=1), "don_share": S.median(axis=1), "don_n": X.notna().sum(axis=1)}, index=idx)


def build(name):
    raw, test_rec, copy = REH[name]
    W_tr, W_te, rec = tables(raw, test_rec)
    W_all = {**W_tr, test_rec: W_te}
    hidden_now = [c for c in ALL_CAMS if c not in W_te.columns or c == TGT]
    vis = [c for c in ALL_CAMS if c not in hidden_now]
    recs = [r for r in W_tr if TGT in W_tr[r].columns]
    prof = plaza_profile({r: W_tr[r] for r in W_tr})
    wd = T.weekday_of(rec, test_rec)
    trn = T.build_hidden(W_all, rec, prof, recs, TGT, vis)
    Wt = W_te.drop(columns=[TGT], errors="ignore")
    tst = hidden_rows(Wt, TGT, vis, prof, wd, with_target=False)
    part = partner(rec, test_rec, recs)
    trn["same_week"] = (trn.rec == part).astype("float32")
    tst["same_week"] = 1.0
    D = pd.concat([donor_feats(W_all, rec, r, trn.index[trn.rec == r], recs + [test_rec]).set_index(trn.index[trn.rec == r])
                   for r in recs])
    for c in D.columns:
        trn[c] = D[c].reindex(trn.index).values
    Dt = donor_feats(W_all, rec, test_rec, tst.index, recs)
    for c in Dt.columns:
        tst[c] = Dt[c].values
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[(b["copy"] == copy) & (b.kind == "hidden") & (b.cam == TGT)]
    if name == "Fri18":
        b = b[b.hid.astype(str).str.contains(TGT)]
    b = b.dropna(subset=["y", "ref"]).drop_duplicates("tod").set_index("tod")
    tst = tst.reindex(b.index)
    print(f"{name}: train rows {len(trn)} from {len(recs)} recordings (partner {part}, {int(trn.same_week.sum())} rows), "
          f"test rows {len(tst)}, visible {len(vis)} cams", flush=True)
    return trn, tst, b, vis


def variants(trn, tst, vis):
    f = hidden_feats(vis)
    rep = np.r_[np.arange(len(trn)), np.repeat(np.where(trn.same_week.values == 1)[0], 2)]
    V = {"base": (f, np.arange(len(trn))), "week": (f + ["same_week"], np.arange(len(trn))),
         "week3": (f + ["same_week"], rep), "donor": (f + ["don_x", "don_share", "don_n"], np.arange(len(trn))),
         "all": (f + ["same_week", "don_x", "don_share", "don_n"], rep)}
    out = {}
    for k, (cols, ix) in V.items():
        out[k] = (trn.iloc[ix][cols].values.astype("float32"), np.log1p(trn.iloc[ix].y.values).astype("float32"),
                  tst[cols].values.astype("float32"))
    return out


def gbm_fit_predict(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    p = dict(T.PARAMS, seed=seed)
    m = lgb.train(p, lgb.Dataset(Xtr, ytr), 400)
    return m.predict(Xte)


def main(models=("v2", "latest", "gbm")):
    from tabpfn.constants import ModelVersion
    rows, t0 = [], time.time()
    for name in REH:
        trn, tst, b, vis = build(name)
        den = np.abs(b.ref - b.y).sum()
        for vname, (Xtr, ytr, Xte) in variants(trn, tst, vis).items():
            for mdl in models:
                if mdl == "gbm":
                    lp = gbm_fit_predict(Xtr, ytr, Xte)
                else:
                    ver = ModelVersion.V2 if mdl == "v2" else None  # None = the package default (latest), as local_gpu.py
                    lp = tabpfn_version(Xtr, ytr, Xte, ver)
                p = np.clip(np.expm1(lp), 0, None)
                s = np.abs(p - b.y.values).sum() / den
                rows.append({"rehearsal": name, "variant": vname, "model": mdl, "score": s})
                print(f"  {name:6s} {vname:6s} {mdl:7s} {s:.4f}  ({time.time() - t0:.0f}s)", flush=True)
                np.save(ROOT / "logs" / f"dspec_{name}_{vname}_{mdl}.npy", p)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "d_specialist.csv", index=False)
    P = R.pivot_table(index=["variant", "model"], columns="rehearsal", values="score")
    P["mean"] = P.mean(axis=1)
    print("\n" + P.round(3).sort_values("mean").to_string())


def tabpfn_version(Xtr, ytr, Xte, ver, seed=0, cap=10000):
    import torch
    from tabpfn import TabPFNRegressor
    import local_gpu
    local_gpu._tokens()
    if len(Xtr) > cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    if ver is None:
        m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=seed)
    else:
        m = TabPFNRegressor.create_default_for_version(ver, device="cuda", ignore_pretraining_limits=True, random_state=seed)
    m.fit(Xtr, ytr)
    p = np.concatenate([np.asarray(m.predict(Xte[j:j + 1000], output_type="median")) for j in range(0, len(Xte), 1000)])
    del m; torch.cuda.empty_cache()
    return p


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("v2", "latest", "gbm"))
