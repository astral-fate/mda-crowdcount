"""G63: LimiX (tabular foundation model, 2M / 16M / LimiX-2 400M) as a 7th hidden-camera member next to the six TabPFN
generations of G41 (production since v47/v56slot: equal mean of the six = 'equal_all').
Same 12 cells as G41 (BG: rehearsals A, E, D, Sat19 x cams B, G; D: rehearsals B, C, F, Fri18 x cam D), same features,
same log1p target, same 10k-row context cap. The six TabPFN predictions are reused from logs/tabpfn_gen_<mode>_preds.pkl.
PRE-REGISTERED candidate (set before running): equal7 = mean(six TabPFN generations + LimiX size S).
Bar: equal7 beats equal_all by > 0.01 on the 12-cell mean AND in >= 7 of 12 cells. Otherwise FAIL, not built.
  python experiments/exp_limix_hidden.py SIZE   (SIZE = 2M | 16M | L2)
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
from exp_tabpfn_generations import GENS  # noqa: E402


def main(size="16M"):
    import torch
    from limix_wrap import LimiXReg
    m = LimiXReg(size)
    rows, t0 = [], time.time()
    out = ROOT / "logs" / f"limix_hidden_{size}.csv"
    for mode in ("BG", "D"):
        saved = pd.read_pickle(ROOT / "logs" / f"tabpfn_gen_{mode}_preds.pkl")
        tgts, reh = MODES[mode]
        EP.TGTS, EP.REH = tgts, reh
        for name in reh:
            prod, _, _, b, vis = EP.build(name)
            f = hidden_feats(vis)
            for tgt in tgts:
                bt = b[b.cam == tgt].set_index("tod")
                den = np.abs(bt.ref - bt.y).sum()
                sc = lambda p: float(np.abs(np.asarray(p) - bt.y.values).sum() / den)
                sv = saved[(saved.rehearsal == name) & (saved.cam == tgt)].set_index("tod").reindex(bt.index)
                assert np.allclose(sv.y.values, bt.y.values), f"saved truth mismatch {name} {tgt}"
                trn, tst = prod[tgt]
                Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
                Xte = tst.reindex(bt.index)[f].values.astype("float32")
                lx = np.clip(np.expm1(predict(m, Xtr, ytr, Xte)), 0, None)
                torch.cuda.empty_cache()
                six = sv[GENS].values.T
                res = {"equal_all": sc(six.mean(0)), "limix": sc(lx), "equal7": sc(np.vstack([six, lx]).mean(0)),
                       "half": sc(0.5 * six.mean(0) + 0.5 * lx)}
                for k, s in res.items():
                    rows.append(dict(mode=mode, rehearsal=name, cam=tgt, variant=k, score=s))
                print(f"  {mode} {name:5s} {tgt} " + " ".join(f"{k} {s:.3f}" for k, s in res.items())
                      + f" ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    R = pd.DataFrame(rows)
    Pv = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    base = Pv.loc["equal_all"]
    S = pd.DataFrame({"mean": Pv.mean(axis=1), "wins_vs_equal_all": Pv.lt(base, axis=1).sum(axis=1)})
    print(Pv.round(3).to_string())
    print(S.round(4).to_string())
    d = S.loc["equal7", "mean"] - S.loc["equal_all", "mean"]
    w = int(S.loc["equal7", "wins_vs_equal_all"])
    print(f"VERDICT LimiX-{size}: equal7 vs equal_all {d:+.4f}, better in {w}/{Pv.shape[1]} cells -> "
          + ("PASS" if d < -0.01 and w >= 7 else "FAIL") + " (bar: < -0.01 and >= 7/12)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "16M")
