"""Error budget on the real test-day folds (validation bank v2 rows of 20260918 / 20260919), current best recipe v27ms.

For each hole kind, three "if we knew X" scores (MAE / host-reference MAE, lower is better):
  ours         v27ms as submitted
  level fixed  ours, but every hole group shifted so its mean error is zero (group = one forecast window, one hidden
               camera-day, one missing gap): what is left once the LEVEL is right (only shape + noise remain)
  noise floor  predicting the true 9-minute centred median of the released series: the minute-to-minute scatter
               no model can predict (a lower bound for any method)
Headroom = (ours - noise floor) / 4 points of the final score per kind (each kind is 25% of the score).

  python experiments/exp_error_budget.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import backtest_validation as V  # noqa: E402

TEST = ["20260918_1100", "20260919_1100"]


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[b["copy"].isin(TEST)].reset_index(drop=True)
    b["p"] = V.predict(b, V.RECIPES["v27ms"])
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rel = te[te.id.isna()]
    smooth = {}
    for (r, c), g in rel.groupby(["recording", "unit"]):
        s = g.set_index("minute_of_day").people.sort_index()
        s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
        smooth[(r, c)] = s.rolling(9, center=True, min_periods=3).median()
    b["oracle"] = [smooth.get((d, c), pd.Series(dtype=float)).get(int(t), np.nan) for d, c, t in zip(b.day, b.cam, b.tod)]
    # hole groups for the level-fixed score
    b["grp"] = ""
    f = b.kind.isin(["forecast", "hidden-future"])
    b.loc[f, "grp"] = b.loc[f, ["day", "cam", "now", "hid"]].apply(lambda r: "|".join(map(str, r)), axis=1)
    h = b.kind == "hidden"
    b.loc[h, "grp"] = b.loc[h, ["day", "cam", "hid"]].apply(lambda r: "|".join(map(str, r)), axis=1)
    m = b.kind == "missing"
    s = b[m].sort_values(["day", "round", "cam", "tod"])
    gid = ((s.tod.diff() != 1) | (s.cam != s.cam.shift()) | (s["round"] != s["round"].shift())).cumsum()
    b.loc[s.index, "grp"] = "m" + gid.astype(str)
    b["p_level"] = b.p - b.groupby("grp").apply(lambda g: (g.p - g.y).median(), include_groups=False).reindex(b.grp).values
    rows = []
    for k in V.KINDS:
        g = b[(b.kind == k) & b.oracle.notna() & b.p.notna()]
        den = np.abs(g.ref - g.y).sum()
        r = {"kind": k, "rows": len(g), "ours": np.abs(g.p - g.y).sum() / den,
             "level fixed": np.abs(g.p_level - g.y).sum() / den, "noise floor": np.abs(g.oracle - g.y).sum() / den}
        r["headroom (score pts)"] = (r["ours"] - r["noise floor"]) / 4
        r["of which level"] = (r["ours"] - r["level fixed"]) / 4
        rows.append(r)
    T = pd.DataFrame(rows)
    print(T.round(4).to_string(index=False))
    print("\nper camera, hidden (ours vs level fixed):")
    g = b[b.kind == "hidden"]
    print(g.groupby("cam").apply(lambda x: pd.Series({
        "ours": np.abs(x.p - x.y).sum() / np.abs(x.ref - x.y).sum(),
        "level fixed": np.abs(x.p_level - x.y).sum() / np.abs(x.ref - x.y).sum(), "rows": len(x)}),
        include_groups=False).round(3).to_string())
    T.to_csv(ROOT / "logs" / "error_budget.csv", index=False)


if __name__ == "__main__":
    main()

