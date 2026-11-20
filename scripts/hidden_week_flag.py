"""Hidden-camera TabPFN with a "same week" flag (experiments/exp_sameweek_tabpfn.py: test-day folds, cameras whose
other test day is visible 0.530 -> 0.463, better in 7/10 cases).

Rebuilds v10's hidden TabPFN payload (same rows, checked equal), adds one column: 1 for rows from the test week
(the other test day; for the real holes B/G are visible on Saturday and D on Friday) and for the rows to predict,
0 for the training week. Runs TabPFN v2 + latest on the local GPU and writes a copy of a base preds dir with only the
hidden rows of tabpfn.csv replaced.

  python scripts/hidden_week_flag.py <base preds name> <new name>      e.g.  v27ms v29wk
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
import train as T  # noqa: E402
from common import ALL_CAMS, TRAIN_CAMS, load, wide  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402


def main(base, new):
    cfg = yaml.safe_load(open(ROOT / "configs" / "v10.yaml"))
    old = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    W_all = {**W_tr, **W_te}
    prof = pd.read_csv(ROOT / "models" / "v10" / "profile.csv", index_col=0).iloc[:, 0]
    holes = te[te.id.notna()]
    payload, index = {}, {}
    for r, W in W_te.items():
        wd = T.weekday_of(rec, r)
        recs = list(W_tr) + [o for o in W_te if o != r]
        vis_h = [v for v in ALL_CAMS if v not in T.HIDDEN[r]]
        H = holes[holes.recording == r]
        for tgt in T.HIDDEN[r]:
            f = hidden_feats(vis_h)
            trn = P.hidden_train_rows(cfg, W_all, rec, prof, recs, tgt, vis_h)
            k = f"hidden|{r}|{tgt}"
            Xtr = trn[f].values.astype("float32")
            same = np.array_equal(np.nan_to_num(Xtr, nan=-9e9), np.nan_to_num(old[k]["Xtr"], nan=-9e9))
            assert same, f"{k}: rebuilt rows differ from v10's payload"
            flag = trn.rec.isin(list(W_te)).values.astype("float32")
            hte = hidden_rows(W, tgt, vis_h, prof, wd, with_target=False)
            hh = H[(H.kind == "hidden") & (H.unit == tgt)]
            Xte = hte.reindex(hh.minute_of_day.values)[f].values.astype("float32")
            payload[k] = dict(Xtr=np.c_[Xtr, flag], ytr=np.log1p(trn.y.values).astype("float32"),
                              Xte=np.c_[Xte, np.ones(len(Xte), "float32")])
            index[k] = hh.id.values
            print(k, "rows", len(Xtr), "test-week rows", int(flag.sum()), "| matches v10 payload", same, flush=True)
    d = ROOT / "data" / "preds" / new
    d.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "data" / "preds" / base).glob("*.csv"):
        (d / f.name).write_bytes(f.read_bytes())
    pay = d / "tabpfn_hidden_week_payload.pkl"
    pickle.dump(payload, open(pay, "wb"))
    tab = pd.read_csv(d / "tabpfn.csv").set_index("id")
    for v in ("v2", "latest"):
        out = d / f"tabpfn_hidden_week_{v}.pkl"
        subprocess.run([sys.executable, "scripts/local_gpu.py", "tabpfn", "--payload", str(pay), "--out", str(out),
                        "--version", v], cwd=ROOT, check=True)
        pred = pickle.load(open(out, "rb"))
        for k, ids in index.items():
            new_vals = np.clip(np.expm1(pred[k]), 0, None)
            before = tab.loc[ids, f"tabpfn_{v}"].values
            tab.loc[ids, f"tabpfn_{v}"] = new_vals
            print(v, k, "mean before", round(float(np.mean(before)), 1), "after", round(float(np.mean(new_vals)), 1))
    tab.reset_index().to_csv(d / "tabpfn.csv", index=False)
    print("wrote", d / "tabpfn.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
