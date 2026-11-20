"""Fine-tuned Chronos-2 (TSMixup, as in production) for the replica tests, so replica scores include Chronos.
Fold = replica recording; it fine-tunes on every recording except that one (as in production).
--mask K adds K test-shaped copies of every dense series (30-min blanks after random nows) to the fine-tune set.
--multivar fine-tunes and predicts all cameras of a recording jointly (Chronos-2 group attention across cameras)
instead of one univariate series per camera (no TSMixup in that mode).

  python scripts/replica_chronos.py --seeds 0 1 2 3 [--mask 0] [--tag base]
  -> data/replica/chronos_<tag>_s<seed>.pkl  (format read by pipeline.stage_chronos)"""
import argparse, os, pickle, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train as T  # noqa: E402
from chronos_ft_tasks import series_dicts, split_tasks  # noqa: E402
from chronos_mixup import mixup  # noqa: E402
from chronos_tasks import task  # noqa: E402
from common import wide  # noqa: E402

REP = ROOT / "data" / "replica"


def multi_dicts(W, r, rec, cams):
    """one multivariate item per recording with a FIXED camera list (Chronos-2 fit needs equal variate counts;
    a camera absent that day is an all-NaN variate), prayer covariates."""
    from features import DAYINFO
    from prayer import prayer_features
    T.weekday_of(rec, r)
    day, wd = DAYINFO[r]
    pf = prayer_features(day, W.index.values, wd)
    return [{"target": W.reindex(columns=cams).T.values.astype("float32"),
             "past_covariates": {k: pf[k].values.astype("float32") for k in ("pr_since", "pr_until", "pr_near")},
             "future_covariates": {k: None for k in ("pr_since", "pr_until", "pr_near")}}]


def payload(mask_k, seed, multivar=False):
    P = {}
    for tag in ("A", "B"):
        raw = REP / tag / "raw"
        tr, te, rec = (pd.read_csv(raw / f) for f in ("train.csv", "test.csv", "recordings.csv"))
        W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
        (R, W), = W_te.items()
        train = []
        cams = [c for c in T.TRAIN_CAMS if c not in T.HIDDEN[R]]
        sd = (lambda w, r, rec: multi_dicts(w, r, rec, cams)) if multivar else series_dicts
        for r, w in W_tr.items():
            train += sd(w, r, rec)
            if mask_k and T.is_dense(w) and len(w) >= 600:
                for nows in T.blank_schedules(w, mask_k, seed * 100 + sorted(W_tr).index(r)):
                    train += [dict(s, masked=True) for s in sd(T.apply_blanks(w, nows), r, rec)]
        tasks = []
        for now in sorted(te[te.kind == "forecast"].now_minute_of_day.unique()):
            Wn = W.copy()
            Wn.loc[Wn.index > now, :] = np.nan
            tasks.append(task(Wn, R, int(now), rec))
        if multivar:  # keep only cameras with some history; remember their order to split predictions later
            test = []
            for now in sorted(te[te.kind == "forecast"].now_minute_of_day.unique()):
                Wn = W.reindex(columns=cams).copy()
                Wn.loc[Wn.index > now, :] = np.nan
                t = task(Wn, R, int(now), rec)
                test.append(dict(t, key=("test", *t["key"]), cams=cams))
        else:
            test = [dict(t, key=("test", *t["key"])) for t in split_tasks(tasks)]
        P[R] = dict(train=train, eval=[], test=test)
        print(tag, R, {k: len(v) for k, v in P[R].items()}, flush=True)
    if not multivar:
        P = mixup(P, seed)
    for d in P.values():  # the fine-tune API only takes target / covariates
        d["train"] = [{k: v for k, v in s.items() if k != "masked"} for s in d["train"]]
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--mask", type=int, default=0)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--multivar", action="store_true")
    a = ap.parse_args()
    procs, cams_of = [], {}
    for s in a.seeds:
        pay = REP / f"chronos_payload_{a.tag}_s{s}.pkl"
        P = payload(a.mask, s, a.multivar)
        for f, d in P.items():
            for t in d["test"]:
                cams_of[t["key"]] = t.get("cams")
            d["test"] = [{k: v for k, v in t.items() if k != "cams"} for t in d["test"]]
        pickle.dump(P, open(pay, "wb"))
        out = REP / f"chronos_{a.tag}_s{s}.pkl"
        cmd = [sys.executable, "-m", "modal", "run", "modal_app/chronos_ft.py", "--payload", str(pay), "--out", str(out),
               "--run", f"rep_{a.tag}_s{s}", "--steps", str(a.steps), "--seed", str(42 + s)]
        print("$", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    for p in procs:
        _, err = p.communicate()
        if p.returncode:
            sys.exit(err.decode(errors="ignore")[-1500:])
    if a.multivar:  # (n_cams*15,) predictions -> one per camera, the key format stage_chronos reads
        for s in a.seeds:
            out = REP / f"chronos_{a.tag}_s{s}.pkl"
            pred = pickle.load(open(out, "rb"))
            for f, res in pred.items():
                for w in ("zero", "ft"):
                    new = {}
                    for key, m in res[w].items():
                        cams = cams_of[key]
                        for i, c in enumerate(cams):
                            new[(*key, c)] = m.reshape(len(cams), 15)[i]
                    res[w] = new
            pickle.dump(pred, open(out, "wb"))
    print("done")
