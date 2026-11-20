"""Validation bank v2: fine-tuned Chronos-2 forecaster (+ its zero-shot output) and the Chronos-2 gap filler for the new
replica copies (scripts/replica_layouts.py), on the local GPU.

Fold = the copy's SOURCE recording: one fine-tune per source (and seed), trained on that copy's train.csv (every
recording except the source, plus the real test days' released rows), then it predicts every copy sharing that
source. Task keys carry the copy tag at the end, so copies never collide.

  python scripts/replica_v2_models.py chronos --tags C D E F S1 S2 S3 S4 --seeds 0 1 2 3
        -> data/replica/chronos_<tag>_s<seed>.pkl   ({source: {"ft"|"zero": {("test", rec, now, cam): (15,)}}})
  python scripts/replica_v2_models.py imputer --tags C D E F S1 S2 S3 S4
        -> data/replica/<tag>/chronos_ms_ft.csv
A and B keep their original files (scripts/replica_chronos.py, scripts/chronos_imputer.py).
"""
import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from replica_layouts import BY_TAG  # noqa: E402

REP = ROOT / "data" / "replica"
CKPT = ROOT / "models" / "chronos_ckpt"


def folds(tags):
    out = {}
    for t in tags:
        out.setdefault(BY_TAG[t].source, []).append(t)
    return out


def raw(tag):
    d = REP / tag / "raw"
    return tuple(pd.read_csv(d / f) for f in ("train.csv", "test.csv", "recordings.csv"))


def train_frames(tag):
    from common import wide
    tr, _, rec = raw(tag)
    return wide(tr, rec)


def released(tag):
    from common import wide
    _, te, rec = raw(tag)
    (R, W), = wide(te[te.id.isna()], rec).items()
    return R, W, te, rec


def split_pred(pred):
    """{source: {use: {(..., tag): m}}} -> {tag: {source: {use: {(...): m}}}} (the format stage_chronos reads)."""
    out = {}
    for src, res in pred.items():
        res = {u: d for u, d in res.items() if u in ("ft", "zero")}  # drop run metadata ("secs", "cfg")
        tags = {k[-1] for u in res.values() for k in u}
        for t in tags:
            out.setdefault(t, {})[src] = {u: {k[:-1]: m for k, m in d.items() if k[-1] == t} for u, d in res.items()}
    return out


def chronos_payload(tags, seed):
    from chronos_ft_tasks import series_dicts, split_tasks
    from chronos_mixup import mixup
    from chronos_tasks import task
    P = {}
    for src, group in folds(tags).items():
        _, _, rec0 = raw(group[0])
        train = [s for r, w in train_frames(group[0]).items() for s in series_dicts(w, r, rec0)]
        test = []
        for t in group:
            R, W, te, rec = released(t)
            tasks = []
            for now in sorted(te[te.kind == "forecast"].now_minute_of_day.unique()):
                Wn = W.copy()
                Wn.loc[Wn.index > now, :] = np.nan
                tasks.append(task(Wn, R, int(now), rec))
            test += [dict(x, key=("test", *x["key"], t)) for x in split_tasks(tasks)]
        P[src] = dict(train=train, eval=[], test=test)
        print("chronos fold", src, group, "train", len(train), "test", len(test), flush=True)
    P = mixup(P, seed)
    for d in P.values():
        d["train"] = [{k: v for k, v in s.items() if k != "masked"} for s in d["train"]]
    return P


def run_gpu(job, payload, out, run, **kw):
    from common import gpu_cmd
    cmd = gpu_cmd(job, payload, out, run=run, **kw)
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    shutil.rmtree(CKPT / run, ignore_errors=True)  # checkpoints are not reused; the disk is nearly full


def chronos(tags, seeds, steps=2000):
    for s in seeds:
        pay, out = REP / f"chronos_payload_v2_s{s}.pkl", REP / f"chronos_v2_s{s}.pkl"
        pickle.dump(chronos_payload(tags, s), open(pay, "wb"))
        run_gpu("chronos_ft", pay, out, f"rep_v2_s{s}", steps=steps, seed=42 + s)
        for t, p in split_pred(pickle.load(open(out, "rb"))).items():
            pickle.dump(p, open(REP / f"chronos_{t}_s{s}.pkl", "wb"))
            print("wrote", f"chronos_{t}_s{s}.pkl", {u: len(v) for src in p.values() for u, v in src.items()}, flush=True)


def imputer(tags, steps=1500):
    import gapfill as G
    from chronos_imputer import K, items
    P, Ms = {}, {}
    for src, group in folds(tags).items():
        _, _, rec0 = raw(group[0])
        train = [s for r, w in train_frames(group[0]).items() for s in items(w, r, rec0)]
        tasks = []
        for t in group:
            R, W, te, rec = released(t)
            Ms[t] = te[(te.recording == R) & (te.kind == "missing")]
            tasks += [dict(x, key=("rep", t) + x["key"]) for x in G.tasks_for(W, R, rec, Ms[t], ranked=K)]
        P[src] = {"train": train, "tasks": tasks}
        print("imputer fold", src, group, "train", len(train), "tasks", len(tasks), flush=True)
    pay, out = REP / "imp_payload_v2.pkl", REP / "imp_pred_v2.pkl"
    pickle.dump(P, open(pay, "wb"))
    run_gpu("imputer_ft", pay, out, "imp_v2", steps=steps)
    pred = pickle.load(open(out, "rb"))
    for src, group in folds(tags).items():
        for t in group:
            sub = {k[2:]: v for k, v in pred[src].items() if k[0] == "rep" and k[1] == t}
            c = G.combine(sub, Ms[t], src)[["id", "chronos_ms"]].rename(columns={"chronos_ms": "chronos_ms_ft"})
            c.to_csv(REP / t / "chronos_ms_ft.csv", index=False)
            print("wrote", t, "chronos_ms_ft rows", len(c), "non-null", int(c.chronos_ms_ft.notna().sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["chronos", "imputer"])
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    a = ap.parse_args()
    chronos(a.tags, a.seeds) if a.job == "chronos" else imputer(a.tags)
