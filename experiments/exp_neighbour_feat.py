"""G66 (2026-11-19): kriging-style "neighbour estimate" input for the hidden camera (lit review item #5).
For each visible camera v, from the TRAINING rows only (other days, target known):
  k_v = median(y) / median(x_v)          (ratio scale, x_v = 5-min centred mean count of v)
  w_v = max(corr(log1p y, log1p x_v), 0) ** 4
  estimate(row) = sum_v w_v k_v x_v / sum_v w_v   over the visible cameras present in that row
Two new columns, ne_c5 = log1p(estimate from 5-min means) and ne_x = log1p(estimate from raw minutes), are added to
the production hidden features; all six TabPFN generations are refit; the equal mean is compared with the saved
equal mean without the columns (logs/tabpfn_gen_{mode}_preds.pkl, same rows, same truth).
PRE-REGISTERED (written before running): primary = camera D cells (mode D: rehearsals B, C, F, Fri18).
  Bar: six-gen equal mean WITH the columns beats WITHOUT by > 0.01 on the 4-cell D mean AND in >= 3/4 D cells.
  B/G cells (mode BG, 8 cells) are reported as a sanity check only.
  python experiments/exp_neighbour_feat.py D|BG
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
from exp_tabpfn_generations import GENS, make  # noqa: E402


def neighbour(trn, tst, vis):
    y = trn.y.values.astype(float)
    k, w = {}, {}
    for v in vis:
        x = np.expm1(trn[f"{v}_c5"].values.astype(float))
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
        if ok.sum() < 50:
            continue
        c = np.corrcoef(np.log1p(y[ok]), np.log1p(x[ok]))[0, 1]
        if not np.isfinite(c) or c <= 0:
            continue
        k[v], w[v] = np.median(y[ok]) / max(np.median(x[ok]), 1e-6), c ** 4

    def est(df, col):
        num, den = np.zeros(len(df)), np.zeros(len(df))
        for v in k:
            x = np.expm1(df[f"{v}_{col}"].values.astype(float))
            ok = np.isfinite(x)
            num[ok] += w[v] * k[v] * x[ok]; den[ok] += w[v]
        return np.log1p(np.where(den > 0, num / np.maximum(den, 1e-12), np.nan))
    for df in (trn, tst):
        df["ne_c5"], df["ne_x"] = est(df, "c5"), est(df, "x")
    return sorted(k, key=lambda v: -w[v])[:3]


def main(mode="D"):
    import torch
    tgts, reh = MODES[mode]
    EP.TGTS, EP.REH = tgts, reh
    saved = pd.read_pickle(ROOT / "logs" / f"tabpfn_gen_{mode}_preds.pkl")
    models = {g: make(g) for g in GENS}
    rows, t0 = [], time.time()
    for name in reh:
        prod, _, _, b, vis = EP.build(name)
        f = hidden_feats(vis) + ["ne_c5", "ne_x"]
        for tgt in tgts:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            sc = lambda p: float(np.abs(np.asarray(p) - bt.y.values).sum() / den)
            sv = saved[(saved.rehearsal == name) & (saved.cam == tgt)].set_index("tod").reindex(bt.index)
            assert np.allclose(sv.y.values, bt.y.values), f"saved truth mismatch {name} {tgt}"
            trn, tst = prod[tgt]
            trn, tst = trn.copy(), tst.copy()
            top = neighbour(trn, tst, vis)
            Xtr, ytr = trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32")
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            P = []
            for g in GENS:
                P.append(np.clip(np.expm1(predict(models[g], Xtr, ytr, Xte)), 0, None))
                torch.cuda.empty_cache()
            ne_only = np.expm1(tst.reindex(bt.index)["ne_c5"].values)
            r = dict(mode=mode, rehearsal=name, cam=tgt, without=sc(sv[GENS].values.mean(1)), with_ne=sc(np.mean(P, 0)),
                     ne_alone=sc(np.nan_to_num(ne_only)), top_neighbours=" ".join(top))
            rows.append(r)
            print({a: (round(b_, 4) if isinstance(b_, float) else b_) for a, b_ in r.items()}, f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "logs" / f"neighbour_feat_{mode}.csv", index=False)
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    d, w = R.with_ne.mean() - R.without.mean(), int((R.with_ne < R.without).sum())
    tag = "PASS" if (mode == "D" and d < -0.01 and w >= 3) else ("FAIL" if mode == "D" else "info")
    print(f"VERDICT G66 [{mode}] with_ne vs without {d:+.4f}, better in {w}/{len(R)} cells -> {tag}"
          + (" (bar: < -0.01 and >= 3/4)" if mode == "D" else " (sanity check only)"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D")
