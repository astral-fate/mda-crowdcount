"""Week calibration for hidden / hidden-future (docs/data_explained.md idea 1).

The test week is 6-30% busier than the training week, by camera, so the hidden models (which learn a camera's level
from both weeks) are biased per camera. In the real test the hidden place is VISIBLE on the other day of the same
week (B, G hidden Fri 09-18 but released Sat 09-19; D hidden Sat but released Fri), and the bank already holds an
out-of-sample prediction of that camera on that other day (cv2 folds: 09-19 hides B+G together, 09-18 hides D alone,
exactly the real visible sets). So: measure the camera's bias on the other same-week day, apply it here.

    k = sum(truth) / sum(pred)   on the other same-week day, same camera (hidden rows; optional +/-W min window)
    pred' = pred * clip(k, 0.6, 1.6) ** alpha

Validation: cameras hidden one at a time on BOTH test days (A, C, E, F, H) in both directions; the production
blends (v10 weights, as in v18). The replica days cannot be used (no camera is hidden on both).
  python experiments/exp_week_calib.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import error_analysis as E  # noqa: E402

TD = ["20260918_1100", "20260919_1100"]
OTHER = {TD[0]: TD[1], TD[1]: TD[0]}
b = E.add_blends(pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl"))
b = b[b.day.isin(TD)]
SRC = b[b.kind == "hidden"]


def k_of(src, tods, win):
    """bias factor per target minute: const (win=None) or a +/-win minute window around each tod (fallback const)."""
    k0 = src.y.sum() / src.v10.sum()
    if win is None:
        return np.full(len(tods), k0)
    s = src.sort_values("tod")
    t, y, p = s.tod.values, s.y.values, s.v10.values
    out = np.empty(len(tods))
    for i, x in enumerate(tods):
        m = np.abs(t - x) <= win
        out[i] = y[m].sum() / p[m].sum() if m.sum() >= 20 else k0
    return out


def run(kind, win, alpha, cams):
    g = b[(b.kind == kind) & b.cam.isin(cams)]
    pred = g.v10.values.copy()
    for (d, c), idx in g.groupby(["day", "cam"]).groups.items():
        src = SRC[(SRC.day == OTHER[d]) & (SRC.cam == c)]
        if len(src) < 60:
            continue
        loc = g.index.get_indexer(idx)
        k = np.clip(k_of(src, g.tod.values[loc], win), 0.6, 1.6)
        pred[loc] = g.v10.values[loc] * k ** alpha
    err = np.abs(pred - g.y.values)
    r = {"pooled": err.sum() / g.refabs.sum()}
    for d in TD:
        m = (g.day == d).values
        r[d[4:8]] = err[m].sum() / g.refabs.values[m].sum()
    for c in cams:
        m = (g.cam == c).values
        r[c[-1]] = err[m].sum() / g.refabs.values[m].sum()
    return r


if __name__ == "__main__":
    both = ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"]
    print("bias factor k = truth / v10 prediction on hidden rows, per camera and test day:")
    kk = SRC[SRC.cam.isin(both + ["cam_B", "cam_G", "cam_D"])].groupby(["cam", "day"]).apply(lambda s: s.y.sum() / s.v10.sum())
    print(kk.unstack().round(3).to_string())
    for kind in ("hidden", "hidden-future"):
        res = {}
        for win in (None, 90, 45):
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                if alpha == 0 and win is not None:
                    continue
                res[f"{'const' if win is None else f'+/-{win}'} a={alpha}"] = run(kind, win, alpha, both)
        print(f"\n=== {kind}: cameras A C E F H, test days (lower is better; a=0 is v18 as is)")
        print(pd.DataFrame(res).T.round(4).to_string())
