"""TSMixup (Chronos paper) for our data: convex mixes of full-day camera series aligned on minute_of_day
(prayer surges line up across days), added to each fold's fine-tuning set. Fold-safe: only series
already in that fold's training set are mixed.

  python src/chronos_mixup.py [seed] [out]     (reads data/cache/chronos_ft_payload.pkl)"""
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT

CACHE = ROOT / "data" / "cache"


def mixup(P, seed):
    rng = np.random.default_rng(seed)
    for fold, d in P.items():
        full = [s for s in d["train"] if len(s["target"]) >= 600 and not s.get("masked")]  # 11:00-21:14 recordings
        mix = []
        for _ in range(3 * len(full)):
            k = int(rng.integers(2, 4))
            idx = rng.choice(len(full), k, replace=False)
            lam = rng.dirichlet(np.ones(k))
            n = min(len(full[i]["target"]) for i in idx)
            # mix in log space so big and small cameras contribute shape, then back to counts with a random scale
            logs = [np.log1p(full[i]["target"][:n]) - np.nanmean(np.log1p(full[i]["target"][:n])) for i in idx]
            y = np.expm1(sum(l * x for l, x in zip(lam, logs)) + rng.uniform(np.log(5), np.log(300)))
            cov = {c: v[:n] for c, v in full[idx[0]]["past_covariates"].items()}
            mix.append({"target": y.astype("float32"), "past_covariates": cov,
                        "future_covariates": dict(full[idx[0]]["future_covariates"])})
        d["train"] = d["train"] + mix
        print(fold, "train series", len(d["train"]), "(+", len(mix), "mixup)")
    return P


if __name__ == "__main__":
    SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    OUT = sys.argv[2] if len(sys.argv) > 2 else str(CACHE / "chronos_ft_payload_mixup.pkl")
    pickle.dump(mixup(pickle.load(open(CACHE / "chronos_ft_payload.pkl", "rb")), SEED), open(OUT, "wb"))
