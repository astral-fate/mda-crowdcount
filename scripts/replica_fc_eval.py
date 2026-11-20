"""Forecast blends on the replica: any set of replica Chronos prediction files vs GBM / TabPFN of a replica run.
  python scripts/replica_fc_eval.py r11 base mask [mv]"""
import pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_replica as S


def chronos_cols(T, tag):
    files = sorted((ROOT / "data" / "replica").glob(f"chronos_{tag}_s[0-9].pkl"))
    look = {}
    for f in files:
        for res in pickle.load(open(f, "rb")).values():
            for key, m in res["ft"].items():
                _, r, now, cam = key
                for h in range(15):
                    look.setdefault((r, int(now), cam, int(now) + h + 1), []).append(max(float(m[h]), 0))
    return T.apply(lambda x: np.mean(look[(x.recording, int(x.now_minute_of_day), x.unit, int(x.minute_of_day))])
                   if (x.recording, int(x.now_minute_of_day), x.unit, int(x.minute_of_day)) in look else np.nan, axis=1), len(files)


if __name__ == "__main__":
    name, tags = sys.argv[1], sys.argv[2:]
    T = S.frame(name)
    F = T[T.kind == "forecast"].copy()
    R = lambda p, g=None: round(float(np.abs(p - F.truth).sum() / np.abs(F.ref - F.truth).sum()), 4)
    print("gbm", R(F.gbm), "tab_v2", R(F.tabpfn_v2), "tab_latest", R(F.tabpfn_latest), "gbm.2+tab.8", R(.2 * F.gbm + .8 * F.tabpfn_v2))
    for t in tags:
        F[t], n = chronos_cols(F, t)
        print(f"chronos[{t}] x{n} alone", R(F[t]), {w: R(w * F[t] + (1 - w) * (.2 * F.gbm + .8 * F.tabpfn_v2)) for w in (0.1, 0.2, 0.3, 0.5)})
