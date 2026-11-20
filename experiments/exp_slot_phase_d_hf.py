"""G60: Rawdah 20-minute slot phase as an input for the camera D HIDDEN-FUTURE model (GBM alone = Saturday production,
G12 / dp_hfgbm). G55 found the slot phase helps camera D HIDDEN (TabPFN, 8/8 rehearsal cells, v56slot); hidden-future was
not tested. Slot starts at :00 / :20 / :40, D peaks ~3 min after each start.
Inputs added: phase of the TARGET minute (tod mod 20) and its sin / cos. Model: production GBM (T.PARAMS, 400 rounds,
log1p target), seeds 0, 1, 2 averaged; same 4 camera D rehearsals and test windows as G12 / G16 (exp_d_specialist_hf.py).
Bar (fixed before running): better than production by more than 0.005 on the mean AND on at least 3 of 4 rehearsals;
per-seed results are printed as a stability check.
  python experiments/exp_slot_phase_d_hf.py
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

SLOT = ["slot_phase", "slot_sin", "slot_cos"]


def add_slot(d):
    ph = (d["tod"].astype(int).values % 20).astype(float)
    return d.assign(slot_phase=ph, slot_sin=np.sin(2 * np.pi * ph / 20), slot_cos=np.cos(2 * np.pi * ph / 20))


def main():
    import lightgbm as lgb
    rows, t0 = [], time.time()
    for name in REH:
        trn, tst, b, vis = build(name)
        trn, tst = add_slot(trn), add_slot(tst)
        f0 = hidden_future_feats(vis)
        den = np.abs(b.ref - b.y).sum()
        for tag, cols in (("prod", f0), ("+slot phase", f0 + SLOT)):
            ps = []
            for seed in (0, 1, 2):
                m = lgb.train(dict(T.PARAMS, seed=seed), lgb.Dataset(trn[cols], np.log1p(trn.y)), 400)
                ps.append(m.predict(tst[cols]))
                s1 = np.abs(np.clip(np.expm1(ps[-1]), 0, None) - b.y.values).sum() / den
                rows.append(dict(rehearsal=name, variant=tag, seed=seed, score=s1))
            s = np.abs(np.clip(np.expm1(np.mean(ps, axis=0)), 0, None) - b.y.values).sum() / den
            rows.append(dict(rehearsal=name, variant=tag, seed="avg", score=s))
            print(f"  {name:6s} {tag:12s} 3-seed {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "slot_phase_d_hf.csv", index=False)
    P = R.pivot_table(index=["rehearsal", "seed"], columns="variant", values="score")
    P["delta"] = P["+slot phase"] - P["prod"]
    print("\n" + P.round(4).to_string())
    A = P.xs("avg", level="seed")
    print(f"\n3-seed average: mean delta {A.delta.mean():+.4f}; rehearsals better {int((A.delta < 0).sum())}/{len(A)}; "
          f"per-seed cells better {int((P.drop('avg', level='seed').delta < 0).sum())}/{len(P) - len(A)}")
    ok = A.delta.mean() < -0.005 and (A.delta < 0).sum() >= 3
    print("PASS" if ok else "FAIL", "(bar: mean < -0.005 and >= 3/4 rehearsals better)")


if __name__ == "__main__":
    main()
