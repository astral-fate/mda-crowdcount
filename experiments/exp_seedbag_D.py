"""G67 (2026-11-20): SEED BAGGING of the six TabPFN generations for Saturday camera D hidden.
Each generation is refit with random_state = seed (TabPFN's internal ensemble: feature/target transforms, subsets).
Seed 0 = the saved G41 predictions (logs/tabpfn_gen_D_preds.pkl). Seeds 1..4 are fit here, one seed per call,
and appended to logs/seedbag_D_preds.pkl (same rows, same truth, asserted).
PRE-REGISTERED (written before running; variance reduction, so the G61 seed bar applies, not the 0.01 bar):
  candidate  bag5 = equal mean over 6 generations x 5 seeds (0..4).
  baseline   typical single-seed run = mean over seeds s of the score of the 6-gen equal mean with seed s alone.
  Bar: bag5 better than the typical single-seed run by > 0.001 on the 4-cell D mean AND in >= 3/4 D cells.
  Reported only: bag3 (seeds 0-2), bag5 vs the saved seed 0.
  python experiments/exp_seedbag_D.py fit <seed>     # ~70 s per seed on the RTX 2060
  python experiments/exp_seedbag_D.py score
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]
OUT = ROOT / "logs" / "seedbag_D_preds.pkl"


def fit(seed):
    import torch
    from features import hidden_feats
    import exp_pooled_hidden as EP
    from exp_perday_median import predict
    from exp_hidden_residual_transfer import MODES
    from exp_tabpfn_generations import make
    tgts, reh = MODES["D"]
    EP.TGTS, EP.REH = tgts, reh
    saved = pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl")
    models = {g: make(g, seed) for g in GENS}
    out, t0 = [], time.time()
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        f = hidden_feats(vis)
        for tgt in tgts:
            bt = b[b.cam == tgt].set_index("tod")
            sv = saved[(saved.rehearsal == name) & (saved.cam == tgt)].set_index("tod").reindex(bt.index)
            assert np.allclose(sv.y.values, bt.y.values), f"saved truth mismatch {name} {tgt}"
            trn, tst = prod[tgt]
            Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            P = {}
            for g in GENS:
                P[g] = np.clip(np.expm1(predict(models[g], Xtr, ytr, Xte)), 0, None)
                torch.cuda.empty_cache()
            out.append(pd.DataFrame({"seed": seed, "rehearsal": name, "cam": tgt, "tod": bt.index.values,
                                     "y": bt.y.values, "ref": bt.ref.values, **P}))
            print(f"  seed {seed} {name} {tgt} done ({time.time() - t0:.0f}s)", flush=True)
    new = pd.concat(out)
    if OUT.exists():
        old = pd.read_pickle(OUT)
        new = pd.concat([old[old.seed != seed], new])
    new.to_pickle(OUT)


def score():
    s0 = pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl").assign(seed=0)
    A = pd.concat([s0, pd.read_pickle(OUT)])
    seeds = sorted(A.seed.unique())
    print("seeds:", seeds)
    rows = []
    for (r, c), g in A.groupby(["rehearsal", "cam"], sort=False):
        per = {s: x.sort_values("tod") for s, x in g.groupby("seed")}
        y, ref = per[0].y.values, per[0].ref.values
        for s in seeds:
            assert np.allclose(per[s].y.values, y)
        den = np.abs(ref - y).sum()
        sc = lambda p: float(np.abs(p - y).sum() / den)
        m = {s: per[s][GENS].values.mean(1) for s in seeds}
        single = {s: sc(m[s]) for s in seeds}
        rows.append(dict(rehearsal=r, seed0=single[0], typical_single=float(np.mean(list(single.values()))),
                         single_min=min(single.values()), single_max=max(single.values()),
                         bag3=sc(np.mean([m[s] for s in seeds[:3]], 0)), bag_all=sc(np.mean(list(m.values()), 0))))
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    print(R.drop(columns="rehearsal").mean().round(4).to_string())
    d, w = R.bag_all.mean() - R.typical_single.mean(), int((R.bag_all < R.typical_single).sum())
    print(f"VERDICT G67 bag{len(seeds)} vs typical single-seed run {d:+.4f}, better in {w}/4 D cells -> "
          + ("PASS" if d < -0.001 and w >= 3 else "FAIL") + " (bar: < -0.001 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "seedbag_D.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    else:
        score()
