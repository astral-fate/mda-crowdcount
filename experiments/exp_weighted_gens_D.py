"""G64 (2026-11-19): weighted instead of equal mean of the six TabPFN generations for Saturday camera D hidden.
Uses the saved rehearsal predictions (logs/tabpfn_gen_{D,BG}_preds.pkl, from G41); CPU only, no refits.
Cell score = sum|p - y| / sum|ref - y| (same as the competition, per rehearsal x camera).

PRE-REGISTERED (written before running):
  primary candidate  w_all_loo: non-negative weights summing to 1 (simplex grid, step 0.1), chosen to minimise the mean
                     cell score on the 3 OTHER camera-D rehearsals + all 8 B/G cells; scored on the held-out D rehearsal.
  reported only      w_D_loo (fit on the other 3 D cells only), best_single_loo, in-sample optimum (upper bound).
  Bar: w_all_loo beats equal by > 0.01 on the 4-cell D mean AND is better in >= 3 of 4 D cells. Otherwise FAIL.
Note: production adds the Rawdah slot-phase inputs (v56slot) on top of the six gens; this test compares weightings of
the same six members, so a pass would be re-checked with the slot-phase predictions before any build.
  python experiments/exp_weighted_gens_D.py
"""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


def cells(df):
    out = {}
    for (r, c), g in df.groupby(["rehearsal", "cam"]):
        out[(r, c)] = (g[GENS].values, g.y.values, np.abs(g.ref.values - g.y.values).sum())
    return out


def score(cell, w):
    P, y, den = cell
    return float(np.abs(P @ w - y).sum() / den)


GRID = np.array([w for w in itertools.product(range(11), repeat=6) if sum(w) == 10], float) / 10.0


def fit(train):
    S = np.array([[score(c, w) for c in train] for w in GRID]).mean(1)
    return GRID[S.argmin()]


def main():
    D, BG = cells(pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl")), cells(pd.read_pickle(ROOT / "logs" / "tabpfn_gen_BG_preds.pkl"))
    eq = np.full(6, 1 / 6)
    rows = []
    for k in D:
        others = [D[j] for j in D if j != k]
        w_all, w_d = fit(others + list(BG.values())), fit(others)
        singles = [np.eye(6)[i] for i in range(6)]
        w_s = singles[int(np.argmin([np.mean([score(c, s) for c in others]) for s in singles]))]
        r = dict(rehearsal=k[0], equal=score(D[k], eq), w_all_loo=score(D[k], w_all), w_D_loo=score(D[k], w_d),
                 best_single_loo=score(D[k], w_s), w_all=" ".join(f"{x:.1f}" for x in w_all), w_D=" ".join(f"{x:.1f}" for x in w_d))
        rows.append(r)
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    R = pd.DataFrame(rows)
    w_in = fit(list(D.values()))
    print("in-sample optimum (upper bound, not a decision):", w_in, round(np.mean([score(c, w_in) for c in D.values()]), 4))
    m = R[["equal", "w_all_loo", "w_D_loo", "best_single_loo"]].mean()
    print(R.to_string(index=False)); print(m.round(4).to_string())
    d, wins = m.w_all_loo - m.equal, int((R.w_all_loo < R.equal).sum())
    verdict = "PASS" if d < -0.01 and wins >= 3 else "FAIL"
    print(f"VERDICT G64 w_all_loo vs equal {d:+.4f}, better in {wins}/4 D cells -> {verdict} (bar: < -0.01 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "weighted_gens_D.csv", index=False)


if __name__ == "__main__":
    main()
