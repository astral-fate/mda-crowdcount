"""G55: Rawdah 20-minute slot phase as an input for the hidden camera D model (user-supplied Nusuk schedule,
2026-11-08: Rawdah visits are booked in 20-minute slots starting at :00 / :20 / :40, men and women in separate
periods). Camera D shows a 20-min rhythm peaking ~3 min after each slot start (pooled swing 10.3% vs ~6.5% expected
from noise; per day only Sat 12 p=0.02, Sat 5 early morning p=0.11).
Inputs added: phase = minute mod 20, and sin/cos of 2*pi*phase/20. Model: TabPFN v2 .5 + auto .5 (production pair),
seeds 0 and 1, production hidden context. Rehearsals with camera D hidden: B, F (Sat 09-12), C (Fri 09-11), Fri18.
Bar (fixed before running): better than production by > 0.01 on the mean and on most cells.
  MDA_GPU=local python experiments/exp_slot_phase_d.py
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
from features import hidden_feats  # noqa: E402
import exp_pooled_hidden as EP  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402
from exp_hidden_residual_transfer import MODES  # noqa: E402


def add_phase(d):
    ph = (d["tod"].values % 20).astype(float)
    return d.assign(slot_phase=ph, slot_sin=np.sin(2 * np.pi * ph / 20), slot_cos=np.cos(2 * np.pi * ph / 20))


def main(mode="D"):
    import torch
    tgts, reh = MODES[mode]
    EP.TGTS, EP.REH = tgts, reh
    rows, t0 = [], time.time()
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        f0 = hidden_feats(vis)
        f1 = f0 + ["slot_phase", "slot_sin", "slot_cos"]
        for tgt in tgts:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            trn, tst = add_phase(trn), add_phase(tst.reindex(bt.index).assign(tod=bt.index.values))
            for seed in (0, 1):
                ms = [regressor("v2", seed), regressor("latest", seed)]
                for tag, f in (("prod", f0), ("+slot phase", f1)):
                    ps = [np.clip(np.expm1(predict(m, trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32"),
                                                   tst[f].values.astype("float32"), seed=seed)), 0, None) for m in ms]
                    s = np.abs(0.5 * ps[0] + 0.5 * ps[1] - bt.y.values).sum() / den
                    rows.append(dict(rehearsal=name, cam=tgt, seed=seed, variant=tag, score=s))
                    print(f"  {name:5s} {tgt} seed {seed} {tag:12s} {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
                torch.cuda.empty_cache()
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / ("slot_phase_d.csv" if mode == "D" else f"slot_phase_{mode}.csv"), index=False)
    P = R.pivot_table(index=["rehearsal", "cam", "seed"], columns="variant", values="score")
    P["delta"] = P["+slot phase"] - P["prod"]
    print(P.round(4).to_string())
    print(f"mean delta {P.delta.mean():+.4f}; cells better {int((P.delta < 0).sum())}/{len(P)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D")
