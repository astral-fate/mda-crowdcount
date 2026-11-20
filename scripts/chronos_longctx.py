"""Chronos-2 forecast with a longer context (whole day so far) from the SAME fine-tuned checkpoints, on all
4 bank days + the real test. Fine-tunes used a 360-min context; Chronos-2 accepts longer contexts at inference.

  python scripts/chronos_longctx.py build [--ctx 600]   -> data/cache/longctx_payload.pkl
  python -m modal run modal_app/chronos_predict.py --payload data/cache/longctx_payload.pkl --out data/cache/longctx_pred.pkl
  python scripts/chronos_longctx.py collect             -> data/cache/longctx_rows.pkl (bank days), longctx_test.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import chronos_tasks as CT  # noqa: E402
from chronos_ft_tasks import split_tasks  # noqa: E402
from common import load, wide  # noqa: E402

CACHE = ROOT / "data" / "cache"
SEEDS_TD = ["ft_mixup", "ft_mixup_s1", "ft_mixup_s2", "ft_mixup_s3"]
SEEDS_REP = ["rep_base_s0", "rep_base_s1", "rep_base_s2", "rep_base_s3"]
REP = {"20260911_1100": "A", "20260912_1100": "B"}


def masked_tasks(W, r, rec, nows, part):
    out = []
    for now in nows:
        Wn = W.copy()
        Wn.loc[Wn.index > now, :] = np.nan
        out.append(CT.task(Wn, r, int(now), rec))
    return [dict(t, key=(part, *t["key"])) for t in split_tasks(out)]


def build(ctx):
    CT.CTX = ctx
    tr, te, rec = load()
    W_te = wide(te[te.id.isna()], rec)
    bank = pd.read_pickle(CACHE / "bank.pkl")
    P = {}
    for r, W in W_te.items():
        ev_nows = sorted(bank[(bank.kind == "forecast") & (bank.day == r)].now.unique())
        prod_nows = sorted(te[(te.recording == r) & (te.kind == "forecast")].now_minute_of_day.unique())
        tasks = masked_tasks(W, r, rec, ev_nows, "eval") + masked_tasks(W, r, rec, prod_nows, "test")
        for s in SEEDS_TD:
            P[f"/io/ckpt/{s}/{r}/final"] = tasks
    for r, tag in REP.items():
        raw = ROOT / "data" / "replica" / tag / "raw"
        rte, rrec = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "recordings.csv")
        (R, W), = wide(rte[rte.id.isna()], rrec).items()
        nows = sorted(rte[rte.kind == "forecast"].now_minute_of_day.unique())
        tasks = masked_tasks(W, R, rrec, nows, "rep")
        for s in SEEDS_REP:
            P[f"/io/ckpt/{s}/{R}/final"] = tasks
    pickle.dump(P, open(CACHE / "longctx_payload.pkl", "wb"))
    print({k: len(v) for k, v in P.items()})


def collect():
    pred = pickle.load(open(CACHE / "longctx_pred.pkl", "rb"))
    look = {}
    for res in pred.values():
        for key, m in res.items():
            part, r, now, cam = key
            for h in range(15):
                look.setdefault((part, r, int(now), cam, h + 1), []).append(max(float(m[h]), 0.0))
    rows = [dict(part=k[0], day=k[1], now=k[2], cam=k[3], h=k[4], chronos_long=float(np.mean(v))) for k, v in look.items()]
    d = pd.DataFrame(rows)
    d[d.part != "test"].drop(columns="part").to_pickle(CACHE / "longctx_rows.pkl")
    _, te, _ = load()
    H = te[te.id.notna() & (te.kind == "forecast")]
    t = d[d.part == "test"].set_index(["day", "now", "cam", "h"]).chronos_long
    out = pd.DataFrame({"id": H.id.values, "chronos_long": [t.get((x.recording, int(x.now_minute_of_day), x.unit, int(x.horizon)), np.nan)
                                                            for x in H.itertuples()]})
    out.to_csv(CACHE / "longctx_test.csv", index=False)
    print("bank rows", (d.part != "test").sum(), "test holes", out.chronos_long.notna().sum(), "/", len(out))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 600)
    else:
        collect()
