"""G41: every installed TabPFN GENERATION as a hidden-camera member (tabpfn 9.2.0 ships v2, v2.5, v2.6, v3, v3.5,
v3.5-fast; production uses only v2 + the default 'auto'). Pre-registered candidate: the EQUAL-WEIGHT mean of all
generations that run (forecast-combination literature: equal weights over diverse members beat tuned weights).
Bar (set before running): beat production (v2 .5 + auto .5) on most of the cells and by > 0.01 on the mean.
Per-row predictions saved to logs/tabpfn_gen_<mode>_preds.pkl so a candidate can be built without refitting.
  python experiments/exp_tabpfn_generations.py BG|D
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
from features import hidden_feats  # noqa: E402
import exp_pooled_hidden as EP  # noqa: E402
from exp_perday_median import predict  # noqa: E402
from exp_hidden_residual_transfer import MODES  # noqa: E402

GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


def make(gen, seed=0):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    if gen == "auto":
        return TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=seed)
    return TabPFNRegressor.create_default_for_version(ModelVersion(gen), device="cuda", ignore_pretraining_limits=True,
                                                      random_state=seed)


def main(mode="BG"):
    import torch
    tgts, reh = MODES[mode]
    EP.TGTS, EP.REH = tgts, reh
    models = {}
    for g in GENS:
        try:
            models[g] = make(g)
        except Exception as e:  # a generation that cannot load (licence, memory) is reported and skipped
            print(f"  skip {g}: {type(e).__name__}: {str(e)[:120]}", flush=True)
    rows, preds, t0 = [], [], time.time()
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        f = hidden_feats(vis)
        for tgt in tgts:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            sc = lambda p: float(np.abs(np.asarray(p) - bt.y.values).sum() / den)
            trn, tst = prod[tgt]
            Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            P = {}
            for g, m in list(models.items()):
                try:
                    P[g] = np.clip(np.expm1(predict(m, Xtr, ytr, Xte)), 0, None)
                except Exception as e:
                    print(f"  {g} failed on {name} {tgt}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    models.pop(g)
                torch.cuda.empty_cache()
            res = {g: sc(p) for g, p in P.items()}
            if "v2" in P and "auto" in P:
                res["prod(v2+auto)"] = sc(0.5 * P["v2"] + 0.5 * P["auto"])
            res["equal_all"] = sc(np.mean(list(P.values()), axis=0))
            res["median_all"] = sc(np.median(list(P.values()), axis=0))
            for k, s in res.items():
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
            preds.append(pd.DataFrame({"rehearsal": name, "cam": tgt, "tod": bt.index.values, "y": bt.y.values,
                                       "ref": bt.ref.values, **{g: p for g, p in P.items()}}))
            print(f"  {name:5s} {tgt} " + " ".join(f"{k} {s:.3f}" for k, s in res.items()) + f" ({time.time() - t0:.0f}s)",
                  flush=True)
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / f"tabpfn_gen_{mode}.csv", index=False)
        pd.concat(preds).to_pickle(ROOT / "logs" / f"tabpfn_gen_{mode}_preds.pkl")
    Pv = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    Pv["mean"] = Pv.mean(axis=1)
    if "prod(v2+auto)" in Pv.index:
        Pv["wins"] = Pv.drop(columns="mean").lt(Pv.drop(columns="mean").loc["prod(v2+auto)"], axis=1).sum(axis=1)
    print(Pv.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "BG")
