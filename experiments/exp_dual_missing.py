"""Second opinion for the Chronos-2 two-way gap fill on the cv2-style TEST-DAY missing folds (40 simulated gaps
blanked on each test day's released table, 4 rounds per day; frames from experiments/exp_missing_v2.py).

  python experiments/exp_dual_missing.py
"""
import pickle, subprocess, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import gapfill as G
import train as T
from common import ROOT, load, wide
from features import MS_FEATS_V2

CACHE = ROOT / "data" / "cache"
frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
tr, te, rec = load()
W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}


def main():
    tasks, Ms, Wbs = [], {}, {}
    for (hold, k), fr in frames.items():
        w = W[hold].dropna(axis=1, how="all")
        T.RNG = np.random.default_rng(900 + k)
        eg = T.simulate_gaps(w, 40)
        Wb = w.copy()
        for c, s, e in eg:
            Wb.loc[s:e, c] = np.nan
        M = pd.DataFrame([dict(id=f"{c}|{m}", recording=hold, unit=c, minute_of_day=m) for c, s, e in eg for m in range(s, e + 1)])
        have = set(zip(M.unit, M.minute_of_day))
        assert all((c, m) in have for c, m in zip(fr["ev"].cam, fr["ev"].minute_of_day)), "gap layout mismatch"
        Ms[(hold, k)] = M
        for t in G.tasks_for(Wb, hold, rec, M):
            t["key"] = (k,) + t["key"]
            tasks.append(t)
    pay, out = CACHE / "dual_ms_payload.pkl", CACHE / "dual_ms_pred.pkl"
    if not out.exists():
        pickle.dump(tasks, open(pay, "wb"))
        print(len(tasks), "tasks -> Modal", flush=True)
        subprocess.run([sys.executable, "-m", "modal", "run", "modal_app/chronos_impute.py", "--payload", str(pay),
                        "--out", str(out)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    pred = pickle.load(open(out, "rb"))
    BANK = []
    PR = {v: pickle.load(open(CACHE / f"tabpfn_ms_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    P = dict(T.PARAMS, **T.SMALL["lgb"])
    acc = {}
    for (hold, k), fr in frames.items():
        sd, ev = fr["sd"], fr["ev"]
        sub = {key[1:]: v for key, v in pred.items() if key[0] == k}
        cm = G.combine(sub, Ms[(hold, k)], hold).set_index(["unit", "minute_of_day"])
        chr_ = cm.chronos_ms.reindex(list(zip(ev.cam, ev.minute_of_day))).values
        others = pd.concat([v for r, v in others_by.items() if r != hold], ignore_index=True)
        d = pd.concat([others, sd], ignore_index=True)
        wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        g = np.expm1(ev.lref.values + lgb.train(P, lgb.Dataset(d[MS_FEATS_V2], np.log1p(d.y) - d.lref, weight=wts),
                                                T.SMALL["rounds"]).predict(ev[MS_FEATS_V2]))
        t2 = np.expm1(ev.lref.values + PR["v2"][f"{hold}|{k}"])
        tl = np.expm1(ev.lref.values + PR["latest"][f"{hold}|{k}"])
        chr_ = np.where(np.isnan(chr_), ev.ref.values, chr_)
        v10 = .6 * g + .2 * t2 + .2 * tl
        c = {"interp": ev.ref.values, "gbm": g, "tab_v2": t2, "tab_latest": tl, "chronos 2-way": chr_, "v10 blend": v10,
             "v10 .7 + chronos .3": .7 * v10 + .3 * chr_, "v12 blend": .5 * g + .2 * tl + .3 * chr_,
             "v10 .85 + chronos .15": .85 * v10 + .15 * chr_}
        BANK.append(pd.DataFrame({"kind": "missing", "day": hold, "round": k, "cam": ev.cam.values, "tod": ev.minute_of_day.values,
                                  "glen": ev.glen.values, "pos": ev.pos.values, "y": ev.y.values, "ref": ev.ref.values,
                                  "gbm": g, "tabpfn_v2": t2, "tabpfn_latest": tl, "chronos_ms": chr_}))
        for grp in ("all", hold[:8]):
            for n, p in c.items():
                a = acc.setdefault(grp, {}).setdefault(n, [0, 0])
                a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
    for grp, dd in acc.items():
        print(f"MISSING test-day folds [{grp}]", {n: round(a / b, 4) for n, (a, b) in dd.items()}, flush=True)
    pd.concat(BANK, ignore_index=True).to_pickle(CACHE / "bank_testday_ms.pkl")


if __name__ == "__main__":
    main()
