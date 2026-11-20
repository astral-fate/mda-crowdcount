"""Fine-tuned Chronos-2 gap filler (modal_app/chronos_impute_ft.py): payloads for 4 folds, predictions, evaluation.

Fold = one held-out day, fine-tuned on every other day (never on the held-out day):
  20260911_1100 / 20260912_1100 -> replica A / B missing holes
  20260918_1100 / 20260919_1100 -> test-day missing folds (cv2 rounds 0-3) AND the real test's missing holes

  python scripts/chronos_imputer.py build   -> data/cache/imp_payload.pkl
  python scripts/chronos_imputer.py run     -> Modal fine-tunes -> data/cache/imp_pred.pkl
  python scripts/chronos_imputer.py collect -> data/cache/imp_td.pkl, data/replica/<tag>/chronos_ms_ft.csv,
                                              data/cache/chronos_ms_ft_test.csv
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gapfill as G  # noqa: E402
import train as T  # noqa: E402
from common import gpu_cmd, load, wide  # noqa: E402
from features import DAYINFO  # noqa: E402
from prayer import prayer_features  # noqa: E402

CACHE = ROOT / "data" / "cache"
K = 5
REPLICA = {"20260911_1100": "A", "20260912_1100": "B"}
TESTDAYS = ["20260918_1100", "20260919_1100"]


def items(W, r, rec):
    T.weekday_of(rec, r)
    day, wd = DAYINFO[r]
    pf = prayer_features(day, W.index.values, wd)
    out = []
    for c in W.columns:
        y = W[c].values.astype("float32")
        if np.isfinite(y).sum() < 90:
            continue
        names = G.ranked_names(W, c, K)
        cov = {f"o{j + 1}": (W[names[j]].values.astype("float32") if j < len(names) else np.full(len(W), np.nan, "float32"))
               for j in range(K)}
        for k in G.COVS:
            cov[k] = pf[k].values.astype("float32")
        for rev in (False, True):
            f = (lambda a: a[::-1].copy()) if rev else (lambda a: a)
            out.append({"target": f(y), "past_covariates": {k: f(v) for k, v in cov.items()},
                        "future_covariates": {k: None for k in cov}})
    return out


def testday_tasks(W_all, rec, hold):
    frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
    tasks, Ms = [], {}
    for (h, k), _ in frames.items():
        if h != hold:
            continue
        w = W_all[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, 40)
        Wb = w.copy()
        for c, s, e in eg:
            Wb.loc[s:e, c] = np.nan
        M = pd.DataFrame([dict(id=f"{c}|{m}", recording=hold, unit=c, minute_of_day=m) for c, s, e in eg for m in range(s, e + 1)])
        Ms[k] = M
        for t in G.tasks_for(Wb, hold, rec, M, ranked=K):
            t["key"] = ("td", k) + t["key"]
            tasks.append(t)
    return tasks, Ms


def build():
    tr, te, rec = load()
    W_all = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    P = {}
    for fold in list(REPLICA) + TESTDAYS:
        train = []
        for r, w in W_all.items():
            if r != fold:
                train += items(w, r, rec)
        tasks = []
        if fold in REPLICA:
            raw = ROOT / "data" / "replica" / REPLICA[fold] / "raw"
            rte, rrec = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "recordings.csv")
            (R, W), = wide(rte[rte.id.isna()], rrec).items()
            M = rte[(rte.recording == R) & (rte.kind == "missing")]
            tasks += [dict(t, key=("rep",) + t["key"]) for t in G.tasks_for(W, R, rrec, M, ranked=K)]
        else:
            tasks += testday_tasks(W_all, rec, fold)[0]
            M = te[(te.recording == fold) & (te.kind == "missing")]
            tasks += [dict(t, key=("prod",) + t["key"]) for t in G.tasks_for(W_all[fold], fold, rec, M, ranked=K)]
        P[fold] = {"train": train, "tasks": tasks}
        print(fold, "train items", len(train), "tasks", len(tasks), flush=True)
    pickle.dump(P, open(CACHE / "imp_payload.pkl", "wb"))


def run(steps=1500):
    subprocess.run(gpu_cmd("imputer_ft", CACHE / "imp_payload.pkl", CACHE / "imp_pred.pkl", run="imp_v1", steps=steps),
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def collect():
    pred = pickle.load(open(CACHE / "imp_pred.pkl", "rb"))
    tr, te, rec = load()
    W_all = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    td_rows, prod = [], []
    for fold, res in pred.items():
        if fold in REPLICA:
            tag = REPLICA[fold]
            rte = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "test.csv")
            M = rte[(rte.recording == fold) & (rte.kind == "missing")]
            sub = {k[1:]: v for k, v in res.items() if k[0] == "rep"}
            G.combine(sub, M, fold)[["id", "chronos_ms"]].rename(columns={"chronos_ms": "chronos_ms_ft"}).to_csv(
                ROOT / "data" / "replica" / tag / "chronos_ms_ft.csv", index=False)
        else:
            _, Ms = testday_tasks(W_all, rec, fold)
            for k, M in Ms.items():
                sub = {key[2:]: v for key, v in res.items() if key[0] == "td" and key[1] == k}
                c = G.combine(sub, M, fold)
                td_rows.append(pd.DataFrame({"day": fold, "round": float(k), "cam": c.unit, "tod": c.minute_of_day,
                                             "chronos_ms_ft": c.chronos_ms}))
            M = te[(te.recording == fold) & (te.kind == "missing")]
            sub = {k[1:]: v for k, v in res.items() if k[0] == "prod"}
            prod.append(G.combine(sub, M, fold)[["id", "chronos_ms"]].rename(columns={"chronos_ms": "chronos_ms_ft"}))
    pd.concat(td_rows).to_pickle(CACHE / "imp_td.pkl")
    pd.concat(prod).to_csv(CACHE / "chronos_ms_ft_test.csv", index=False)
    print("collected")


if __name__ == "__main__":
    {"build": build, "run": run, "collect": collect}[sys.argv[1]]()
