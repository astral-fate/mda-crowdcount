"""Payload builder + evaluation for Chronos-2 fine-tuning (modal_app/chronos_ft.py).

Folds = the two test recordings. Fold <r> fine-tunes on every other recording (6 train + other test day)
and is evaluated on r's cv2 eval nows (forecast rows, test-day honest proxy); the same model then
forecasts r's real forecast holes.

  python src/chronos_ft_tasks.py build
  python src/chronos_ft_tasks.py eval [--pred data/cache/chronos_ft_pred.pkl]
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
from common import ROOT, load, wide  # noqa: E402
from features import DAYINFO  # noqa: E402
from prayer import prayer_features  # noqa: E402

CACHE = ROOT / "data" / "cache"
COVS = ["pr_since", "pr_until", "pr_near"]


def series_dicts(W, r, rec):
    """one univariate training series per camera, with known-future prayer covariates."""
    T.weekday_of(rec, r)
    day, wd = DAYINFO[r]
    pf = prayer_features(day, W.index.values, wd)
    out = []
    for c in W.columns:
        y = W[c].values.astype("float32")
        if np.isfinite(y).sum() < 90:
            continue
        out.append({"target": y, "past_covariates": {k: pf[k].values.astype("float32") for k in COVS},
                    "future_covariates": {k: None for k in COVS}})
    return out


def split_tasks(tasks):
    """multivariate tasks from chronos_tasks.py -> univariate per camera."""
    out = []
    for t in tasks:
        for i, c in enumerate(t["cams"]):
            y = t["target"][i]
            if not np.isfinite(y).any():
                continue
            out.append({"key": (*t["key"], c), "target": y, "past_covariates": t["past_covariates"],
                        "future_covariates": t["future_covariates"]})
    return out


def build():
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    cv_tasks = pickle.load(open(CACHE / "chronos_tasks_cv.pkl", "rb"))
    test_tasks = pickle.load(open(CACHE / "chronos_tasks_test.pkl", "rb"))
    P = {}
    for fold in ("20260918_1100", "20260919_1100"):
        train = []
        for r, w in W.items():
            if r != fold:
                train += series_dicts(w, r, rec)
        P[fold] = dict(train=train,
                       eval=[dict(t, key=("eval", *t["key"])) for t in split_tasks([t for t in cv_tasks if t["key"][0] == fold])],
                       test=[dict(t, key=("test", *t["key"])) for t in split_tasks([t for t in test_tasks if t["key"][0] == fold])])
        print(fold, {k: len(v) for k, v in P[fold].items()})
    with open(CACHE / "chronos_ft_payload.pkl", "wb") as fh:
        pickle.dump(P, fh)


def preds_frame(pred, which, part):
    rows = []
    for fold, res in pred.items():
        for key, m in res[which].items():
            if key[0] != part:
                continue
            _, r, now, cam = key
            rows.append(pd.DataFrame({"rec": r, "now": now, "cam": cam, "h": np.arange(1, 16), which: m}))
    return pd.concat(rows, ignore_index=True)


def evaluate(pred_path):
    pred = pickle.load(open(pred_path, "rb"))
    d = pd.read_pickle(CACHE / "chronos_cv_rows.pkl")  # cv2 rows with LightGBM fold preds (chronos_tasks.py eval)
    d = d[d.grp == "test"]
    for w in ("zero", "ft"):
        d = d.merge(preds_frame(pred, w, "eval"), on=["rec", "now", "cam", "h"], how="left")
    d = d.dropna(subset=["zero", "ft", "lgbm"])
    base = np.abs(d.ref - d.y).sum()
    c = {"lgbm": d.lgbm, "chronos_zero": d.zero, "chronos_ft": d.ft}
    for w in (0.2, 0.3, 0.5):
        c[f"lgbm+{w}ft"] = (1 - w) * d.lgbm + w * d.ft
    print("test-day folds", {k: round(np.abs(v - d.y).sum() / base, 4) for k, v in c.items()})
    for r, g in d.groupby("rec"):
        b = np.abs(g.ref - g.y).sum()
        print(" ", r, {k: round(np.abs(v[g.index] - g.y).sum() / b, 4) for k, v in c.items()})
    for f, res in pred.items():
        print(f, "fine-tune secs", round(res["secs"]), res["cfg"])


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        evaluate(sys.argv[3] if len(sys.argv) > 3 else CACHE / "chronos_ft_pred.pkl")
