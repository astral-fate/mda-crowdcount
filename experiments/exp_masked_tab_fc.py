"""TabPFN forecaster with test-shaped context rows, checked on the cv2 TEST-DAY folds (the replica already showed
0.509 -> 0.489). Same 5 context bags as exp_push (10k rows each), but the pool also holds dense days re-masked
with random 30-min blank schedules (train.build_forecast_masked, K=20).

  python experiments/exp_masked_tab_fc.py build
  modal run modal_app/tabpfn_hidden.py --payload data/cache/masked_fc_payload.pkl --out data/cache/masked_fc_v2.pkl --version v2
  python experiments/exp_masked_tab_fc.py eval
"""
import pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import exp_tabpfn_fc_hidIM as FI
import train as T
from features import FC_FEATS

CACHE = FI.CACHE
rows = FI.rows


def build():
    P = {}
    for hold in rows["test_recs"]:
        others = [r for r in rows["recs"] if r != hold]
        trn = pd.concat([rows["fc"][r].assign(rec=r) for r in others])
        msk = T.build_forecast_masked(FI.W, FI.rec, FI.prof, others, 20)
        pool = pd.concat([trn, msk], ignore_index=True)
        print(hold, "pool", len(trn), "+ masked", len(msk), flush=True)
        ev = FI.fc_eval(hold)
        for s in range(5):
            smp = pool.sample(10000, random_state=100 + s)
            P[f"fc|{hold}|{s}"] = dict(Xtr=smp[FC_FEATS].values.astype("float32"),
                                       ytr=(np.log1p(smp.y) - smp.lref).values.astype("float32"),
                                       Xte=ev[FC_FEATS].values.astype("float32"))
    pickle.dump(P, open(CACHE / "masked_fc_payload.pkl", "wb"))


def evaluate():
    B = pickle.load(open(CACHE / "push_bag_v2.pkl", "rb"))
    M = pickle.load(open(CACHE / "masked_fc_v2.pkl", "rb"))
    d = pd.read_pickle(CACHE / "fc_blend_rows.pkl")
    add = []
    for hold in rows["test_recs"]:
        ev = FI.fc_eval(hold)[["now", "cam", "h", "lref"]].copy(); ev["rec"] = hold
        ev["bag_raw"] = np.expm1(ev.lref.values[:, None] + np.stack([B[f"fc|{hold}|{s}"] for s in range(5)], 1)).mean(1)
        ev["bag_mask"] = np.expm1(ev.lref.values[:, None] + np.stack([M[f"fc|{hold}|{s}"] for s in range(5)], 1)).mean(1)
        add.append(ev.drop(columns="lref"))
    d = d.merge(pd.concat(add), on=["rec", "now", "cam", "h"])
    d[["rec", "now", "cam", "h", "bag_raw", "bag_mask"]].to_pickle(CACHE / "masked_fc_rows.pkl")
    R = lambda g, p: round(float(np.abs(p - g.y).sum() / np.abs(g.ref - g.y).sum()), 4)
    im = d.cam.isin([f"cam_{c}" for c in "IJKLM"])
    for name, g in [("pooled", d), ("A-H", d[~im]), ("I-M", d[im])] + list(d.groupby("rec")):
        print(f"{str(name)[:8]:8s}", {"tab single": R(g, g.tab_v2), "bag5 raw": R(g, g.bag_raw), "bag5 masked": R(g, g.bag_mask),
                                      "v10 w/ bag raw": R(g, .1 * g.lgbm + .5 * g.chr + .4 * g.bag_raw),
                                      "v10 w/ bag masked": R(g, .1 * g.lgbm + .5 * g.chr + .4 * g.bag_mask)})


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
