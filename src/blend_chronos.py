"""Blend fine-tuned Chronos-2 forecasts into a submission's forecast holes.

  python src/blend_chronos.py --sub submissions/ens_v6.csv --pred data/cache/chronos_ft_pred.pkl --w 0.5 --out submissions/ens_v6_chr.csv

Chronos model for test recording r was fine-tuned on every other recording (never r), and its context
for each forecast hole only contains released rows at or before that hole's `now`.
Weight 0.5 chosen on the test-day folds (src/chronos_ft_tasks.py eval).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RAW  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sub = pd.read_csv(a.sub)
    te = pd.read_csv(RAW / "test.csv")
    holes = te[te.id.notna() & (te.kind == "forecast")]
    pred = pickle.load(open(a.pred, "rb"))
    chr_ = {}
    for fold, res in pred.items():
        for key, m in res["ft"].items():
            if key[0] == "test":
                _, r, now, cam = key
                for h in range(15):
                    chr_[(r, int(now), cam, int(now) + h + 1)] = float(m[h])
    vals = holes.apply(lambda x: chr_.get((x.recording, int(x.now_minute_of_day), x.unit, int(x.minute_of_day)),
                                          np.nan), axis=1)
    cmap = dict(zip(holes.id, vals))
    s = sub.set_index("id").people
    c = pd.Series(cmap)
    miss = int(c.isna().sum())
    c = c.dropna().clip(lower=0)
    s.loc[c.index] = (1 - a.w) * s.loc[c.index] + a.w * c
    out = s.reset_index()
    out.columns = ["id", "people"]
    out["people"] = out.people.round(3)
    out.to_csv(a.out, index=False)
    print(f"blended {len(c)} forecast holes (w={a.w}); {miss} had no Chronos value (kept ensemble); wrote {a.out}")


if __name__ == "__main__":
    main()
