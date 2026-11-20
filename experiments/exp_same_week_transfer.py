"""SPIKE (throwaway): "same-week transfer" for a hidden camera. Take the camera's real curve from a nearby day where it
is visible (the donor day), scale it by how much busier today is than the donor day on the cameras visible on both.

  hidden         pred(t)   = donor_c(t)   x  ratio(t),  ratio = visible cams today / donor day, centred 31-min means
  hidden-future  pred(n+h) = donor_c(n+h) x  ratio(n),  ratio from the last 30 min up to now only (rule: no row after now;
                                                       the donor day is an earlier or other recording)
Judged where the answer is known:
  copies B, F    Saturday 12 Sep with D hidden, donor = Friday 11 Sep (the day before)  <- rehearsal of the final board
                 (final board: Saturday 19 Sep, D hidden, donor Friday 18 Sep)
  copy C         Friday 11 Sep with D hidden, donor = Saturday 12 Sep (the day after)
  test-day folds each camera hidden in turn on 18 / 19 Sep, donor = the other test day (where that camera is visible)
Compared with v27ms's hidden / hidden-future recipe on the same rows, alone and blended.
  python experiments/exp_same_week_transfer.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import backtest_validation as V  # noqa: E402

DONOR = {"B": "20260911_1100", "F": "20260911_1100", "C": "20260912_1100",
         "20260918_1100": "20260919_1100", "20260919_1100": "20260918_1100"}
REAL_HIDDEN = {"20260918_1100": ["cam_B", "cam_G"], "20260919_1100": ["cam_D"]}


def wide_from(path_test, path_train=None):
    te = pd.read_csv(path_test)
    rel = te[te.id.isna()]
    if path_train is not None:
        rel = pd.concat([rel, pd.read_csv(path_train)])
    out = {}
    for r, g in rel.groupby("recording"):
        W = g.pivot_table(index="minute_of_day", columns="unit", values="people")
        out[r] = W.reindex(range(int(W.index.min()), int(W.index.max()) + 1))
    return out


def tables():
    """released rows seen by each copy: {copy: {recording: wide}}"""
    raw = ROOT / "data" / "raw"
    real = wide_from(raw / "test.csv", raw / "train.csv")
    T = {d: real for d in ("20260918_1100", "20260919_1100")}
    for tag in ("B", "C", "F"):
        rr = ROOT / "data" / "replica" / tag / "raw"
        T[tag] = wide_from(rr / "test.csv", rr / "train.csv")
    return T


def predict_group(Wt, Wd, cam, hidden, rows, kind):
    vis = [c for c in Wt.columns if c in Wd.columns and c not in hidden and c != cam
           and Wt[c].notna().mean() > 0.3 and Wd[c].notna().mean() > 0.3]
    if cam not in Wd.columns or not vis:
        return np.full(len(rows), np.nan)
    donor = Wd[cam].rolling(9, center=True, min_periods=3).median()
    st, sd = Wt[vis].sum(axis=1, min_count=max(1, len(vis) // 2)), Wd[vis].sum(axis=1, min_count=max(1, len(vis) // 2))
    if kind == "hidden":
        rt = st.rolling(31, center=True, min_periods=10).mean() / sd.rolling(31, center=True, min_periods=10).mean()
        return np.array([donor.get(int(t), np.nan) * rt.get(int(t), np.nan) for t in rows.tod])
    out = []
    for n, h in zip(rows.now.astype(int), rows.h.astype(int)):
        a, b = st.loc[n - 29:n].mean(), sd.loc[n - 29:n].mean()  # today up to now only
        out.append(donor.get(n + h, np.nan) * (a / b if b and np.isfinite(b) else np.nan))
    return np.array(out)


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[b["copy"].isin(list(DONOR)) & b.kind.isin(["hidden", "hidden-future"])].copy()
    b["ours"] = V.predict(b, V.RECIPES["v27ms"])
    T = tables()
    b["xfer"] = np.nan
    for (cp, kind, hid, cam), g in b.groupby(["copy", "kind", "hid", "cam"], dropna=False):
        day = g.day.iloc[0]
        donor_day = DONOR[cp]
        if cp in ("20260918_1100", "20260919_1100"):
            hidden = set(re.findall(r"cam_[A-M]", str(hid))) | set(REAL_HIDDEN[day])
        else:
            hidden = {"cam_D"}
        Wt, Wd = T[cp][day].copy(), T[cp][donor_day]
        for c in hidden:
            if c in Wt:
                Wt[c] = np.nan  # the fold's hidden cameras are not visible today
        b.loc[g.index, "xfer"] = predict_group(Wt, Wd, cam, hidden | set(REAL_HIDDEN.get(donor_day, [])), g, kind)
    sc = lambda g, c: np.abs(g[c] - g.y).sum() / np.abs(g.ref - g.y).sum()
    b = b[b[["xfer", "ours"]].notna().all(axis=1)]
    for w in (0.3, 0.5):
        b[f"blend{w}"] = (1 - w) * b.ours + w * b.xfer
    cols = ["ours", "xfer", "blend0.3", "blend0.5"]
    rows = []
    for (cp, kind), g in b.groupby(["copy", "kind"]):
        rows.append({"copy": cp, "kind": kind, "rows": len(g), **{c: sc(g, c) for c in cols}})
    print("all cameras:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    d = b[b.cam == "cam_D"]
    rows = [{"copy": cp, "kind": kind, "rows": len(g), **{c: sc(g, c) for c in cols}} for (cp, kind), g in d.groupby(["copy", "kind"])]
    print("\ncamera D only (the final board's hidden camera):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    per = b[b["copy"].isin(["20260918_1100", "20260919_1100"])].groupby(["kind", "cam"]).apply(
        lambda g: pd.Series({c: sc(g, c) for c in ("ours", "blend0.3")}), include_groups=False).round(3)
    print("\ntest-day folds per camera:"); print(per.unstack(0).to_string())
    b.to_pickle(ROOT / "logs" / "same_week_transfer.pkl")


if __name__ == "__main__":
    main()
