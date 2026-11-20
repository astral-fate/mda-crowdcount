"""Build Chronos-2 task files (run on Modal by modal_app/chronos_fc.py) and turn predictions into row-level frames.

  python src/chronos_tasks.py build        -> data/cache/chronos_tasks_{cv,test}.pkl
  (modal run modal_app/chronos_fc.py --tasks ... --out data/cache/chronos_pred_{cv,test}.pkl)
  python src/chronos_tasks.py eval         -> ratios of Chronos / LightGBM / blends on the cv2 rows

Only rows at or before `now` are put in a task's context (rule-safe); covariates are prayer-time
features, which depend only on date and clock.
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
CTX = 360
COVS = ["pr_since", "pr_until", "pr_near"]


def task(W, rec_id, now, rec):
    T.weekday_of(rec, rec_id)
    day, wd = DAYINFO[rec_id]
    hist = W.loc[(W.index <= now) & (W.index > now - CTX)]
    pf_p = prayer_features(day, hist.index.values, wd)
    pf_f = prayer_features(day, np.arange(now + 1, now + 16), wd)
    return dict(key=(rec_id, int(now)), cams=list(W.columns),
                target=hist.T.values.astype("float32"),
                past_covariates={c: pf_p[c].values.astype("float32") for c in COVS},
                future_covariates={c: pf_f[c].values.astype("float32") for c in COVS})


def build():
    import cv2 as C
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    W = {**W_tr, **W_te}
    rows = C.get_rows()
    cv_tasks = []
    for r in rows["recs"]:
        fc = rows["fc"][r]
        nows = sorted(n for n in fc.now.unique() if (n - fc.now.min()) % C.EVAL_STEP == 0)
        cv_tasks += [task(W[r], r, n, rec) for n in nows]
    holes = te[te.id.notna() & (te.kind == "forecast")]
    test_tasks = []
    for (r, now), _ in holes.groupby(["recording", "now_minute_of_day"]):
        Wn = W_te[r].copy()
        Wn.loc[Wn.index > now, :] = np.nan
        test_tasks.append(task(Wn, r, int(now), rec))
    for name, ts in (("cv", cv_tasks), ("test", test_tasks)):
        with open(CACHE / f"chronos_tasks_{name}.pkl", "wb") as fh:
            pickle.dump(ts, fh)
        print(name, len(ts), "tasks")


def to_frame(tasks, preds, transform):
    out = []
    for t in tasks:
        m = preds[transform][t["key"]]
        r, now = t["key"]
        for i, c in enumerate(t["cams"]):
            out.append(pd.DataFrame({"rec": r, "now": now, "cam": c, "h": np.arange(1, 16), "chronos": m[i]}))
    return pd.concat(out, ignore_index=True)


def eval_cv():
    import cv2 as C
    import lightgbm as lgb
    from features import FC_FEATS
    rows = C.get_rows()
    tasks = pickle.load(open(CACHE / "chronos_tasks_cv.pkl", "rb"))
    preds = pickle.load(open(CACHE / "chronos_pred_cv.pkl", "rb"))
    frames = {tr: to_frame(tasks, preds, tr) for tr in ("raw", "log")}
    allrows = []
    for hold in rows["recs"]:
        te = rows["fc"][hold]
        te = te[(te.now - te.now.min()) % C.EVAL_STEP == 0].copy()
        trn = pd.concat([rows["fc"][r] for r in rows["recs"] if r != hold])
        m = lgb.train(dict(T.PARAMS, **T.BIG["lgb"]), lgb.Dataset(trn[FC_FEATS], np.log1p(trn.y) - trn.lref),
                      T.BIG["rounds"])
        te["lgbm"] = np.expm1(te.lref + m.predict(te[FC_FEATS]))
        te["rec"] = hold
        te["grp"] = "test" if hold in rows["test_recs"] else "train"
        allrows.append(te)
        print("  lgbm fold", hold, flush=True)
    d = pd.concat(allrows)
    for tr, f in frames.items():
        d = d.merge(f.rename(columns={"chronos": f"chr_{tr}"}), on=["rec", "now", "cam", "h"], how="left")
    d.to_pickle(CACHE / "chronos_cv_rows.pkl")
    report(d)


def report(d):
    d = d.dropna(subset=["chr_raw", "chr_log", "lgbm"])
    cands = {"ref": d.ref, "lgbm": d.lgbm, "chronos_raw": d.chr_raw, "chronos_log": d.chr_log}
    for w in (0.2, 0.3, 0.5):
        cands[f"lgbm+{w}chr_log"] = (1 - w) * d.lgbm + w * d.chr_log
        cands[f"lgbm+{w}chr_raw"] = (1 - w) * d.lgbm + w * d.chr_raw
    for g in ("train", "test"):
        s = d.grp == g
        base = np.abs(d.ref[s] - d.y[s]).sum()
        print(g, {k: round(np.abs(v[s] - d.y[s]).sum() / base, 4) for k, v in cands.items()})
    new = d.cam.isin(["cam_I", "cam_J", "cam_K", "cam_L", "cam_M"])
    base = np.abs(d.ref[new] - d.y[new]).sum()
    print("cams I-M", {k: round(np.abs(v[new] - d.y[new]).sum() / base, 4) for k, v in cands.items()})


if __name__ == "__main__":
    {"build": build, "eval": eval_cv}[sys.argv[1]]()
