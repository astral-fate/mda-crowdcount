"""Validation bank v2: the two real test days (rows of data/cache/bank.pkl, unchanged) + every replica copy
(scripts/replica_layouts.py, run with configs/replica/r11*.yaml), with every model column the public recipes need.

Columns: copy (test day or layout tag), src_day (source recording; S1-S4 -> "short"; test days -> themselves), kind,
cam, now, h, tod, y, ref, gbm, tabpfn_v2, tabpfn_latest, chronos (fine-tuned, seed mean), chronos_zs, timesfm,
moirai, bolt, moirai_large, moirai_moe, tirex, toto, chronos_mv, chronos_ms_ft, chronos_hidden, hid, round.

  python scripts/bank_v2.py   -> data/cache/bank_v2.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from replica_layouts import BY_TAG, LAYOUTS  # noqa: E402

C, REP = ROOT / "data" / "cache", ROOT / "data" / "replica"
TEST = ["20260918_1100", "20260919_1100"]
ZERO_SHOT = ["timesfm", "moirai", "bolt", "moirai_large", "moirai_moe", "tirex", "toto", "chronos_mv"]
CH_TEST = [C / "chronos_ft_pred_mixup.pkl"] + [C / f"chronos_ft_pred_mixup_s{i}.pkl" for i in (1, 2, 3)]


def fm_long(files, use, part, name):
    """forecast files -> long frame (day, now, cam, h, <name>), averaged over files (seeds)."""
    rows = {}
    for f in files:
        if not Path(f).exists():
            continue
        for _, res in pickle.load(open(f, "rb")).items():
            for k, m in res.get(use, {}).items():
                if k[0] != part:
                    continue
                for h, v in enumerate(np.asarray(m, float).reshape(-1)[:15], start=1):
                    rows.setdefault((k[1], int(k[2]), k[3], h), []).append(max(v, 0.0))
    return pd.DataFrame([(*k, float(np.mean(v))) for k, v in rows.items()], columns=["day", "now", "cam", "h", name])


def add_forecasters(F, files_of, key_day):
    """join zero-shot forecaster columns onto forecast rows F, matching on (key_day, now, cam, h)."""
    for name, (files, use, part) in files_of.items():
        L = fm_long(files, use, part, name).rename(columns={"day": key_day})
        F = F.merge(L, on=[key_day, "now", "cam", "h"], how="left")
    return F


def testdays():
    b = pd.read_pickle(C / "bank.pkl")
    b = b[b.day.isin(TEST)].reset_index(drop=True)
    b["_i"] = np.arange(len(b))
    f = b[b.kind == "forecast"][["_i", "day", "now", "cam", "h"]]
    files = {n: ([C / f"fm_{n}.pkl"], "zero", "eval") for n in ZERO_SHOT}
    files["chronos_zs"] = (CH_TEST, "zero", "eval")
    f = add_forecasters(f, files, "day")
    b = b.merge(f.drop(columns=["day", "now", "cam", "h"]), on="_i", how="left")
    b = b.merge(pd.read_pickle(C / "imp_td.pkl").assign(kind="missing"), on=["kind", "day", "round", "cam", "tod"], how="left")
    b = b.merge(pd.read_pickle(C / "chronos_hidden_ens_rows.pkl").assign(kind="hidden"), on=["kind", "day", "cam", "tod"],
                how="left")
    return b.drop(columns="_i").assign(copy=b.day, src_day=b.day)


def replicas(configs=("r11", "r11v2")):
    """A/B ran with r11 (Chronos = scripts/replica_chronos.py), the new copies with r11v2 (same recipe, per-copy
    Chronos from scripts/replica_v2_models.py)."""
    import score_replica as S
    ex = [("chronos_ms_ft", "chronos_ms_ft.csv", "chronos_ms_ft")]
    T = pd.concat([f for f in (S.frame(c, extra=ex) for c in configs) if f is not None], ignore_index=True)
    assert not T.duplicated(["tag", "id"]).any(), "a copy appears under both configs"
    T = T.rename(columns={"unit": "cam", "minute_of_day": "tod", "now_minute_of_day": "now", "truth": "y",
                          "tag": "copy", "recording": "day"})
    T = T[T.ref.notna()].copy()
    T["h"] = T.tod - T.now
    T["src_day"] = [("short" if BY_TAG[t].short else BY_TAG[t].source) for t in T["copy"]]
    parts = []
    for tag, g in T.groupby("copy"):
        files = {n: ([C / f"fm_{n}_replica.pkl"], "zero", "eval") for n in ZERO_SHOT}
        ch = [REP / f"chronos_base_s{s}.pkl" for s in range(4)] if tag in ("A", "B") else \
            [REP / f"chronos_{tag}_s{s}.pkl" for s in range(4)]
        f = g[g.kind == "forecast"].copy()
        f["_k"] = tag
        f = add_forecasters(f, {n: v for n, v in files.items()}, "_k")
        z = fm_long(ch, "zero", "test", "chronos_zs").rename(columns={"day": "day"})
        f = f.merge(z, on=["day", "now", "cam", "h"], how="left").drop(columns="_k")
        parts.append(pd.concat([f, g[g.kind != "forecast"]], ignore_index=True))
    R = pd.concat(parts, ignore_index=True)
    hx = pd.read_pickle(C / "chronos_hidden_ens_rows.pkl")
    hx = hx[hx.day.isin([BY_TAG["A"].source, BY_TAG["B"].source])].assign(kind="hidden")
    R = R.merge(hx, on=["kind", "day", "cam", "tod"], how="left")
    R.loc[~R["copy"].isin(["A", "B"]), "chronos_hidden"] = np.nan  # the hidden expert was only run for A/B layouts
    return R.drop(columns=["id", "pred"])


def build():
    b = pd.concat([testdays(), replicas()], ignore_index=True)
    order = [l.tag for l in LAYOUTS]
    print(b.groupby(["copy", "kind"]).size().unstack().reindex(TEST + order))
    b.to_pickle(C / "bank_v2.pkl")
    print("wrote", C / "bank_v2.pkl", len(b), "rows")
    return b


if __name__ == "__main__":
    build()
