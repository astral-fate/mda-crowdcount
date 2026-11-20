"""G76 (2026-11-20): COMBINE the two sub-bar camera-D hidden wins: G66 neighbour-estimate columns (six TabPFN
generations refit with them; -0.0034, 3/4) + G68 pooled fine-tuned TabPFN v2 as a 7th member (-0.0024, 3/4).
GPU part on Modal (modal_app/tabpfn_gens_ne.py, one A10G per rehearsal, in parallel).
PRE-REGISTERED (written before running):
  candidate = equal mean of 7 members: six generations WITH the neighbour columns + G68 ft_pool predictions.
  baseline  = production equal mean of the six generations WITHOUT the columns (logs/tabpfn_gen_D_preds.pkl).
  Bar: candidate beats baseline by > 0.01 on the 4 camera-D cells (B, F, C, Fri18) AND in >= 3/4 cells.
  Reported only: six-with-ne alone (must reproduce G66 within ~0.002: 0.6158 / 0.6584 / 0.5375 / 0.5071).
  python experiments/exp_combo_D.py prep | run | score
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
PAY = ROOT / "data" / "cache" / "combo_D_payload.pkl"
PRED = ROOT / "data" / "cache" / "combo_D_pred.pkl"
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


def prep():
    from features import hidden_feats
    import exp_pooled_hidden as EP
    from exp_hidden_residual_transfer import MODES
    from exp_neighbour_feat import neighbour
    tgts, reh = MODES["D"]
    EP.TGTS, EP.REH = tgts, reh
    out = {}
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        f = hidden_feats(vis) + ["ne_c5", "ne_x"]
        bt = b[b.cam == "cam_D"].set_index("tod")
        trn, tst = (x.copy() for x in prod["cam_D"])
        neighbour(trn, tst, vis)
        Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
        if len(Xtr) > 10000:  # identical subsample to exp_perday_median.predict (seed 0)
            idx = np.random.default_rng(0).choice(len(Xtr), 10000, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        out[name] = dict(Xtr=Xtr, ytr=ytr, Xte=tst.reindex(bt.index)[f].values.astype("float32"),
                         tod=bt.index.values, ytrue=bt.y.values, ref=bt.ref.values)
        print(name, Xtr.shape, out[name]["Xte"].shape, flush=True)
    PAY.write_bytes(pickle.dumps(out))
    print("wrote", PAY)


def run():
    import modal
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    tokens = {k: os.environ.get(k, "") for k in ("HF_TOKEN", "TABPFN_TOKEN")}
    pay = pickle.loads(PAY.read_bytes())
    f = modal.Function.from_name("mda-tabpfn-gens-ne", "one")
    names = list(pay)
    res = list(f.starmap([(n, pickle.dumps(pay[n]), tokens) for n in names]))
    PRED.write_bytes(pickle.dumps({n: pickle.loads(r) for n, r in zip(names, res)}))
    print("wrote", PRED)


def score():
    saved = pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl")
    P, pay = pickle.loads(PRED.read_bytes()), pickle.loads(PAY.read_bytes())
    ft = pickle.loads((ROOT / "data" / "cache" / "ft_pooled_D_pred.pkl").read_bytes())
    rows = []
    for name, d in pay.items():
        sv = saved[(saved.rehearsal == name) & (saved.cam == "cam_D")].set_index("tod").reindex(d["tod"])
        assert np.allclose(sv.y.values, d["ytrue"])
        den = np.abs(d["ref"] - d["ytrue"]).sum()
        sc = lambda p: float(np.abs(p - d["ytrue"]).sum() / den)  # noqa: E731
        ne6 = np.c_[[np.clip(np.expm1(P[name][g]), 0, None) for g in GENS]].T
        ftp = np.clip(np.expm1(ft[name]["ft_pool"]), 0, None)
        rows.append(dict(rehearsal=name, prod6=sc(sv[GENS].values.mean(1)), ne6=sc(ne6.mean(1)),
                         combo7=sc(np.c_[ne6, ftp].mean(1)), g68_7=sc(np.c_[sv[GENS].values, ftp].mean(1))))
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    print(R.drop(columns="rehearsal").mean().round(4).to_string())
    d, w = R.combo7.mean() - R.prod6.mean(), int((R.combo7 < R.prod6).sum())
    print(f"VERDICT G76 combo7 vs prod6 {d:+.4f}, better in {w}/4 D cells -> "
          + ("PASS" if d < -0.01 and w >= 3 else "FAIL") + " (bar: < -0.01 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "combo_D.csv", index=False)


if __name__ == "__main__":
    {"prep": prep, "run": run, "score": score}[sys.argv[1]]()
