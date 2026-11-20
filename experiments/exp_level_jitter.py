"""SPIKE (throwaway): LEVEL-JITTER augmentation for the hidden model (G26).

The hidden camera's day level is unobservable on the test day (Friday B/G). Teach the model that explicitly: each
training day's target rows are duplicated K times with the target multiplied by exp(N(0, sigma)) (a synthetic day-level
shift), so the context carries "the same visible cameras can go with a higher or lower level", and the MAE-optimal
(median) answer hedges across levels. Compared with prod (no jitter) on rehearsals A, E (Fri B/G), D (Sat B/G), Sat19.
  python experiments/exp_level_jitter.py [v2|latest] [A E D Sat19]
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
from features import hidden_feats  # noqa: E402
from exp_pooled_hidden import TGTS, build  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402

SIGMAS = [0.1, 0.2, 0.35]
K = 3


def main(ver="v2", names=("A", "E", "D", "Sat19")):
    import torch
    m = regressor(ver)
    rows, t0 = [], time.time()
    for name in names:
        prod, _, _, b, vis = build(name)
        f = hidden_feats(vis)
        for tgt in TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            sc = lambda lp: np.abs(np.clip(np.expm1(lp), 0, None) - bt.y.values).sum() / den
            X = trn[f].values.astype("float32"); ly = np.log1p(trn.y.values).astype("float32")
            res = {"prod": predict(m, X, ly, Xte)}
            rec_codes = pd.factorize(trn.rec)[0]
            for sg in SIGMAS:
                rng = np.random.default_rng(0)
                Xs, ys = [X], [ly]
                for k in range(K):
                    shift = rng.normal(0, sg, rec_codes.max() + 1)[rec_codes].astype("float32")  # one shift per day
                    Xs.append(X); ys.append(ly + shift)
                Xa, ya = np.vstack(Xs), np.concatenate(ys)
                res[f"jit{sg}"] = predict(m, Xa, ya, Xte, cap=10000)
            for k, lp in res.items():
                s = sc(lp)
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
                print(f"  {name:5s} {tgt} {k:8s} {s:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / f"level_jitter_{ver}.csv", index=False)
    P = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    print("\n" + P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "v2", tuple(a[1:]) or ("A", "E", "D", "Sat19"))
