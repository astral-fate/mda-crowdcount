"""G79 (2026-11-20): a SECOND pooled fine-tuned TabPFN for camera D hidden: a newer generation (default v3.5), with the
G66 neighbour-estimate columns added to the pooled table, as an 8th member of the pick-2 hidden recipe. Modal A100.
Pool = every (other recording, camera) pair + the visible cameras of the test day on the fixed template (G68); ne_c5 /
ne_x are computed per target camera from the OTHER-recording rows of that target only (no test-day target values).
PRE-REGISTERED hedge rule (pick 2 only; written before running), against the CURRENT pick-2 recipe combo7
(six generations + ne columns, + G68 fine-tuned v2):
  combo8 = combo7 members + this fine-tuned model. OK if better on the 4-cell mean (B, F, C, Fri18) AND in >= 3/4 cells.
  Reported only: the model alone, its plain (not fine-tuned) version, combo8 with the plain version.
  python experiments/exp_ft_pooled_ne.py prep | run [version] | score [version]
The real Saturday case ("Sat") is in the same payload so one Modal run gives both the test and the final rows."""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
PAY = ROOT / "data" / "cache" / "ft_pooled_ne_payload.pkl"
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]
SAT = "20260919_1100"


def pred(v):
    return ROOT / "data" / "cache" / f"ft_pooled_ne_pred_{v}.pkl"


def add_ne(pool, q, cams):
    from exp_neighbour_feat import neighbour
    pool, q = pool.copy(), q.copy()
    for c in ("ne_c5", "ne_x"):
        pool[c] = np.nan
    for i, X in enumerate(cams):
        mo, mt = (pool.tgt_id == i) & (pool.src == "other"), (pool.tgt_id == i) & (pool.src == "testday")
        if mo.sum() < 50:
            continue
        trn, tst = pool[mo].copy(), (q if X == "cam_D" else pool[mt].copy())
        neighbour(trn, tst, [c for c in cams if c != X])
        pool.loc[mo, ["ne_c5", "ne_x"]] = trn[["ne_c5", "ne_x"]].values
        if X != "cam_D":
            pool.loc[mt, ["ne_c5", "ne_x"]] = tst[["ne_c5", "ne_x"]].values
    return pool, q


def prep():
    import exp_pooled_hidden as EP
    from common import ALL_CAMS
    from exp_hidden_residual_transfer import MODES
    tgts, reh = MODES["D"]
    reh = {**reh, "Sat": (ROOT / "data" / "raw", SAT, SAT)}
    EP.TGTS, EP.REH = tgts, reh
    feats = EP.TEMPLATE + ["tgt_id"] + [f"is_{c}" for c in ALL_CAMS] + ["ne_c5", "ne_x"]
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    sel = te[te.id.notna() & (te.recording == SAT) & (te.kind == "hidden") & (te.unit == "cam_D")]
    out = {}
    for name in reh:
        _, pool, query, b, _ = EP.build(name)
        assert not ((pool.src == "testday") & (pool.tgt_id == ALL_CAMS.index("cam_D"))).any(), "test-day D in the pool"
        if name == "Sat":
            tod, extra = sel.minute_of_day.values, dict(ids=sel.id.values)
        else:
            bt = b[b.cam == "cam_D"].set_index("tod")
            tod, extra = bt.index.values, dict(ytrue=bt.y.values, ref=bt.ref.values)
        pool, q = add_ne(pool, query["cam_D"].reindex(tod), ALL_CAMS)
        assert q.ne_c5.notna().all()
        out[name] = dict(X=pool[feats].values.astype("float32"), y=np.log1p(pool.y.values).astype("float32"),
                         Xq=q[feats].values.astype("float32"), tod=tod, **extra)
        print(name, out[name]["X"].shape, out[name]["Xq"].shape, "pool ne NaN share",
              round(float(pool.ne_c5.isna().mean()), 3), flush=True)
    PAY.write_bytes(pickle.dumps(out))
    print("wrote", PAY)


def run(version="v3.5"):
    import modal
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    tokens = {k: os.environ.get(k, "") for k in ("HF_TOKEN", "TABPFN_TOKEN")}
    pay = pickle.loads(PAY.read_bytes())
    f = modal.Function.from_name("mda-tabpfn-ft-pooled-ne", "one")
    names, res = list(pay), {}
    keep = ("X", "y", "Xq")
    args = [(n, pickle.dumps({k: pay[n][k] for k in keep}), tokens, version) for n in names]
    for n, r in zip(names, f.starmap(args, return_exceptions=True)):
        if isinstance(r, Exception):
            print(n, "FAILED", type(r).__name__, str(r)[:400], flush=True)
            continue
        res[n] = pickle.loads(r)
        print(n, "ok", res[n]["info"], flush=True)
    pred(version).write_bytes(pickle.dumps(res))
    print("wrote", pred(version).name, list(res))


def score(version="v3.5"):
    import exp_combo_D as G76
    P, pay = pickle.loads(pred(version).read_bytes()), pickle.loads(PAY.read_bytes())
    C, cpay = pickle.loads(G76.PRED.read_bytes()), pickle.loads(G76.PAY.read_bytes())
    ft = pickle.loads((ROOT / "data" / "cache" / "ft_pooled_D_pred.pkl").read_bytes())

    def ex(a):
        return np.clip(np.expm1(np.asarray(a, float)), 0, None)
    rows = []
    for n in cpay:
        if n not in P:
            continue
        d, c = pay[n], cpay[n]
        assert np.array_equal(d["tod"], c["tod"]) and np.allclose(d["ytrue"], c["ytrue"])
        den = np.abs(d["ref"] - d["ytrue"]).sum()

        def sc(p):
            return float(np.abs(p - d["ytrue"]).sum() / den)
        m7 = np.c_[np.c_[[ex(C[n][g]) for g in GENS]].T, ex(ft[n]["ft_pool"])]
        f, pl = ex(P[n]["ft"]), ex(P[n]["plain"])
        rows.append(dict(cell=n, combo7=sc(m7.mean(1)), combo8=sc(np.c_[m7, f].mean(1)), ft_alone=sc(f),
                         plain_alone=sc(pl), combo8_plain=sc(np.c_[m7, pl].mean(1)),
                         g68_ft_alone=sc(ex(ft[n]["ft_pool"]))))
    R = pd.DataFrame(rows).set_index("cell")
    print(R.round(4).to_string())
    print(R.mean().round(4).to_string())
    d, w = R.combo8.mean() - R.combo7.mean(), int((R.combo8 < R.combo7).sum())
    print(f"G79 ({version}) combo8 vs combo7 {d:+.4f}, {w}/{len(R)} cells -> "
          + ("HEDGE-OK" if len(R) == 4 and d < 0 and w >= 3 else "NO"))
    R.to_csv(ROOT / "logs" / f"ft_pooled_ne_{version}.csv")


if __name__ == "__main__":
    {"prep": prep, "run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
