"""Validation bank: every held-out validation row from the FOUR honest days in one table, with truth, the host
reference, every base model's prediction and the context needed for error analysis and the gated expert.

  days: 20260918_1100 / 20260919_1100  test-day folds (cv2: test days' own released rows, cameras A-M)
        20260911_1100 / 20260912_1100  replicas (train days masked with the real test layout, cameras A-H)

Model columns (same meaning on every day):
  forecast       gbm, chronos, tabpfn_v2, tabpfn_latest
  hidden         gbm, gbm_mask, tabpfn_v2, tabpfn_latest
  hidden-future  gbm, gbm_mask, tabpfn_v2, tabpfn_latest
  missing        gbm, tabpfn_v2, tabpfn_latest, chronos_ms
  python scripts/bank.py  -> data/cache/bank.pkl
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from prayer import prayer_features  # noqa: E402

CACHE = ROOT / "data" / "cache"
IM = {f"cam_{c}" for c in "IJKLM"}


def testday():
    out = []
    f = pd.read_pickle(CACHE / "fc_blend_rows.pkl")
    mf = pd.read_pickle(CACHE / "masked_fc_rows.pkl")  # 5-bag TabPFN v2 as in production: raw and test-shaped context
    f = f.merge(mf, on=["rec", "now", "cam", "h"], how="left")
    f = f.rename(columns={"rec": "day", "lgbm": "gbm", "chr": "chronos", "bag_raw": "tabpfn_v2", "bag_mask": "tabpfn_v2_mask",
                          "tab_latest": "tabpfn_latest"})
    out.append(f[["day", "cam", "now", "h", "tod", "y", "ref", "gbm", "chronos", "tabpfn_v2", "tabpfn_v2_mask",
                  "tabpfn_latest"]].assign(kind="forecast"))
    out.append(pd.read_pickle(CACHE / "bank_testday_hid.pkl"))
    m = pd.read_pickle(CACHE / "bank_testday_ms.pkl")
    # test-day frames store glen = intervals between the released endpoints (L + 1) and pos = fraction (j + 1)/(L + 1);
    # convert to the replica convention: glen = holes in the gap, pos = 0-based index inside the gap
    m["pos"] = np.rint(m.pos * m.glen).astype(int) - 1
    m["glen"] = m.glen - 1
    out.append(m)
    return pd.concat(out, ignore_index=True).assign(src="testday")


def replica():
    from replica_v12_frame import v12_frame
    a = v12_frame().reset_index(drop=True)
    a = a.rename(columns={"unit": "cam", "minute_of_day": "tod", "now_minute_of_day": "now", "truth": "y", "recording": "day"})
    a["h"] = a.tod - a.now
    a["gbm_mask"] = a.gbm_12
    a["tabpfn_v2_mask"] = a.tabpfn_v2_12
    a = a[a.ref.notna()]
    # missing: gap length / position inside the gap
    m = a.kind == "missing"
    s = a[m].sort_values(["day", "cam", "tod"])
    gid = ((s.tod.diff() != 1) | (s.cam != s.cam.shift()) | (s.day != s.day.shift())).cumsum()
    a.loc[s.index, "glen"] = s.groupby(gid).tod.transform("size")
    a.loc[s.index, "pos"] = s.groupby(gid).cumcount()
    keep = ["kind", "day", "cam", "now", "h", "tod", "y", "ref", "gbm", "gbm_mask", "tabpfn_v2", "tabpfn_v2_mask", "tabpfn_latest",
            "chronos", "chronos_ms", "glen", "pos"]
    return a[[c for c in keep if c in a.columns]].assign(src="replica")


def context(b):
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv").set_index("recording")
    parts = []
    for d, g in b.groupby("day"):
        pf = prayer_features(rec.at[d, "day"], g.tod.values.astype(int), rec.at[d, "weekday"])
        g = g.copy()
        for c in ("pr_since", "pr_until", "pr_near", "pr_id"):
            g[c] = pf[c].values
        g["weekday"] = rec.at[d, "weekday"]
        parts.append(g)
    b = pd.concat(parts, ignore_index=True)
    b["cam_grp"] = np.where(b.cam.isin(IM), "I-M", "A-H")
    b["lref"] = np.log1p(b.ref)
    b["refabs"] = (b.ref - b.y).abs()
    return b


if __name__ == "__main__":
    b = context(pd.concat([testday(), replica()], ignore_index=True))
    b = b[b.y.notna() & b.ref.notna()]
    b.to_pickle(CACHE / "bank.pkl")
    print(b.groupby(["kind", "src", "day"]).size().unstack(["src", "day"]).fillna(0).astype(int))
