"""Missing gaps: TabPFN with same-day context (in-context learning on the test day's own simulated gaps).
Needs data/cache/ms_v2_frames.pkl + ms_v2_others.pkl from experiments/exp_missing_v2.py.
  python experiments/exp_missing_tabpfn.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_ms_payload.pkl --out data/cache/tabpfn_ms_pred_<v>.pkl --version <v>
  python experiments/exp_missing_tabpfn.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train as T
from common import ROOT
from features import MS_FEATS, MS_FEATS_V2

CACHE = ROOT / "data" / "cache"
frames = pickle.load(open(CACHE / "ms_v2_frames.pkl", "rb"))
others_by = pickle.load(open(CACHE / "ms_v2_others.pkl", "rb"))
F = MS_FEATS_V2


def build():
    P = {}
    for (hold, k), fr in frames.items():
        sd = fr["sd"].sample(min(8000, len(fr["sd"])), random_state=k)
        oth = pd.concat([v for r, v in others_by.items() if r != hold]).sample(2000, random_state=k)
        ctx = pd.concat([sd, oth])
        P[f"{hold}|{k}"] = dict(Xtr=ctx[F].values.astype("float32"),
                                ytr=(np.log1p(ctx.y) - ctx.lref).values.astype("float32"),
                                Xte=fr["ev"][F].values.astype("float32"))
    pickle.dump(P, open(CACHE / "tabpfn_ms_payload.pkl", "wb"))
    print(len(P), "cases")


def evaluate():
    PR = {v: pickle.load(open(CACHE / f"tabpfn_ms_pred_{v}.pkl", "rb")) for v in ("v2", "latest")}
    P = dict(T.PARAMS, **T.SMALL["lgb"])
    acc = {}
    for (hold, k), fr in frames.items():
        sd, ev = fr["sd"], fr["ev"]
        others = pd.concat([v for r, v in others_by.items() if r != hold], ignore_index=True)
        d = pd.concat([others, sd], ignore_index=True)
        wts = np.r_[np.sqrt(others.ref + 1).values, 3 * np.sqrt(sd.ref + 1).values]
        res = {}
        for name, feats in (("gbm base", MS_FEATS), ("gbm +corr", MS_FEATS_V2)):
            m = lgb.train(P, lgb.Dataset(d[feats], np.log1p(d.y) - d.lref, weight=wts), T.SMALL["rounds"])
            res[name] = m.predict(ev[feats])
        for v in ("v2", "latest"):
            res[f"tabpfn {v}"] = PR[v][f"{hold}|{k}"]
        res["tabpfn avg"] = (res["tabpfn v2"] + res["tabpfn latest"]) / 2
        res["gbm+corr & tab avg"] = (res["gbm +corr"] + res["tabpfn avg"]) / 2
        for n, lp in res.items():
            p = np.expm1(ev.lref.values + lp)
            a = acc.setdefault(n, [0, 0])
            a[0] += np.abs(p - ev.y.values).sum(); a[1] += np.abs(ev.ref.values - ev.y.values).sum()
    print("MISSING (realistic, same-day)", {n: round(a / b, 4) for n, (a, b) in acc.items()})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
