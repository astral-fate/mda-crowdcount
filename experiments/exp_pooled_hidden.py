"""SPIKE (throwaway): POOLED hidden model = one TabPFN context for "predict camera X from the others", for every camera X,
INCLUDING the test day's own visible cameras as labelled rows. Production trains one model per target camera on other
days only, so it never sees the test day's regime (Friday B/G: public 0.81, rehearsal 0.871 vs Saturday 0.598).

Feature template is fixed over ALL_CAMS (a target's own columns are NaN) + the target's integer id + one-hot.
  prod       production: per-target context, hidden_feats(visible), other days only (reproduces the bank baseline)
  pool       random 10k rows from all (day, target) pairs incl. the test day's visible cameras
  pool_tgt   all rows of the target camera (other days) + all test-day rows + random others up to 10k
  pool_td    test-day rows repeated 2x + all target rows + random others up to 10k
Rehearsals (bank_v2 truth + host reference): A, E = Friday 11 Sep with B/G hidden; D = Saturday 12 Sep with B/G hidden;
Sat19 = real Saturday fold with B/G hidden. Go = Friday B/G improves by >= 0.04 without hurting Saturday.
  python experiments/exp_pooled_hidden.py [v2|latest] [A E D Sat19]
"""
import os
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
from exp_d_specialist import tables, tabpfn_version  # noqa: E402

TGTS = ["cam_B", "cam_G"]
REH = {"A": (ROOT / "data" / "replica" / "A" / "raw", "20260911_1100", "A"),
       "E": (ROOT / "data" / "replica" / "E" / "raw", "20260911_1100", "E"),
       "D": (ROOT / "data" / "replica" / "D" / "raw", "20260912_1100", "D"),
       "Sat19": (ROOT / "data" / "raw", "20260919_1100", "20260919_1100")}
TEMPLATE = hidden_feats(ALL_CAMS)
CAP = 10000


def pooled_rows(W, X, prof, wd, with_target=True):
    """hidden_rows for target X with every other present camera visible, mapped onto the fixed template."""
    vis = [c for c in ALL_CAMS if c in W.columns and c != X]
    d = hidden_rows(W, X, vis, prof, wd, with_target=with_target)
    out = d.reindex(columns=TEMPLATE + ["y"])
    out["tgt_id"] = ALL_CAMS.index(X)
    for c in ALL_CAMS:
        out[f"is_{c}"] = float(c == X)
    return out


def build(name):
    raw, test_rec, copy = REH[name]
    W_tr, W_te, rec = tables(raw, test_rec)
    W_te = W_te.drop(columns=[c for c in TGTS if c in W_te.columns])  # Sat19 fold: B/G are really visible; hide them
    W_all = {**W_tr, test_rec: W_te}
    vis = [c for c in ALL_CAMS if c in W_te.columns]
    prof = plaza_profile({r: W_tr[r] for r in W_tr})
    wd = T.weekday_of(rec, test_rec)
    # production contexts (per target, other days only, production features)
    prod = {}
    for tgt in TGTS:
        recs = [r for r in W_tr if tgt in W_tr[r].columns]
        trn = T.build_hidden(W_all, rec, prof, recs, tgt, vis)
        tst = hidden_rows(W_te, tgt, vis, prof, wd, with_target=False)
        prod[tgt] = (trn, tst)
    # pooled rows: every (recording, target) pair on the template
    parts = []
    for r, W in W_tr.items():
        for X in [c for c in ALL_CAMS if c in W.columns]:
            parts.append(pooled_rows(W, X, prof, T.weekday_of(rec, r), True).assign(rec=r, src="other"))
    for X in vis:
        parts.append(pooled_rows(W_te, X, prof, wd, True).assign(rec=test_rec, src="testday"))
    pool = pd.concat(parts, ignore_index=True)
    pool = pool[pool.y.notna()]
    query = {tgt: pooled_rows(W_te, tgt, prof, wd, False) for tgt in TGTS}
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[(b["copy"] == copy) & (b.kind == "hidden") & (b.cam.isin(TGTS))]
    if name == "Sat19":
        b = b[b.hid.astype(str).str.contains("cam_B")]
    b = b.dropna(subset=["y", "ref"]).drop_duplicates(["cam", "tod"])
    print(f"{name}: pool rows {len(pool)} ({int((pool.src == 'testday').sum())} from the test day, "
          f"{int(pool.tgt_id.isin([ALL_CAMS.index(t) for t in TGTS]).sum())} of the targets), truth rows {len(b)}", flush=True)
    return prod, pool, query, b, vis


def contexts(pool, tgt, seed=0):
    rng = np.random.default_rng(seed)
    is_t = (pool.tgt_id == ALL_CAMS.index(tgt)).values
    td = (pool.src == "testday").values
    rest = np.where(~is_t & ~td)[0]
    def fill(idx):
        k = max(CAP - len(idx), 0)
        return np.r_[idx, rng.choice(rest, min(k, len(rest)), replace=False)]
    return {"pool": rng.choice(len(pool), min(CAP, len(pool)), replace=False),
            "pool_tgt": fill(np.where(is_t | td)[0]),
            "pool_td": fill(np.r_[np.where(is_t | td)[0], np.where(td)[0]])}


def main(ver="v2", names=("A", "E", "D", "Sat19")):
    from tabpfn.constants import ModelVersion
    V = ModelVersion.V2 if ver == "v2" else None
    feats = TEMPLATE + ["tgt_id"] + [f"is_{c}" for c in ALL_CAMS]
    only = os.environ.get("POOL_VARIANTS")          # e.g. "prod,pool" to skip the slower variants
    only = set(only.split(",")) if only else None
    tag = os.environ.get("POOL_TAG", ver)
    rows, preds, t0 = [], [], time.time()
    for name in names:
        prod, pool, query, b, vis = build(name)
        for tgt in TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            f = hidden_feats(vis)
            lp = tabpfn_version(trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32"),
                                tst.reindex(bt.index)[f].values.astype("float32"), V)
            s = np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
            rows.append(dict(rehearsal=name, cam=tgt, variant="prod", score=s))
            preds.append(pd.DataFrame(dict(rehearsal=name, cam=tgt, variant="prod", tod=bt.index.values,
                                           y=bt.y.values, ref=bt.ref.values, pred=np.clip(np.expm1(lp), 0, None))))
            print(f"  {name:5s} {tgt} prod      {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
            q = query[tgt].reindex(bt.index)
            for vname, idx in contexts(pool, tgt).items():
                if only and vname not in only:
                    continue
                ctx = pool.iloc[idx]
                lp = tabpfn_version(ctx[feats].values.astype("float32"), np.log1p(ctx.y.values).astype("float32"),
                                    q[feats].values.astype("float32"), V)
                s = np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
                rows.append(dict(rehearsal=name, cam=tgt, variant=vname, score=s))
                preds.append(pd.DataFrame(dict(rehearsal=name, cam=tgt, variant=vname, tod=bt.index.values,
                                               y=bt.y.values, ref=bt.ref.values, pred=np.clip(np.expm1(lp), 0, None))))
                print(f"  {name:5s} {tgt} {vname:9s} {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / f"pooled_hidden_{tag}.csv", index=False)
        pd.concat(preds, ignore_index=True).to_pickle(ROOT / "logs" / f"pooled_hidden_{tag}_preds.pkl")
    P = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    print("\n" + P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "v2", tuple(a[1:]) or ("A", "E", "D", "Sat19"))
