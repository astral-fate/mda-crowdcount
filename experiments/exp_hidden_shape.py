"""G34: hidden-camera inputs are shaped differently on test days (TrafficFlowBench 'train on test-shaped masks').
Donor lag features at +-20 min are NaN ~76% on the real Friday (30-min blanks after each forecast now) vs 12-20% in
training. Variants (TabPFN v2 .5 + latest .5, production features, per target camera):
  prod    production context, raw test features
  fill    test-day donor series linearly interpolated inside gaps before building test features (training unchanged)
  mask2   training = production rows + test-shaped rows (2 random blank schedules per dense day)
  mask2f  mask2 + fill
Rehearsals A, E (Fri 09-11 B/G), D (Sat 09-12 B/G), Sat19 (real Saturday B/G fold).
  python experiments/exp_hidden_shape.py [A E D Sat19]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import train as T  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402
import exp_pooled_hidden as EP  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402
from common import plaza_profile  # noqa: E402
from exp_d_specialist import tables  # noqa: E402


def main(names=("A", "E", "D", "Sat19")):
    import torch
    ms = {"v2": regressor("v2"), "latest": regressor("latest")}
    rows, t0 = [], time.time()
    for name in names:
        prod, _, _, b, vis = EP.build(name)
        raw, test_rec, _ = EP.REH[name]
        W_tr, W_te, rec = tables(raw, test_rec)
        W_te = W_te.drop(columns=[c for c in EP.TGTS if c in W_te.columns])
        W_all = {**W_tr, test_rec: W_te}
        prof = plaza_profile({r: W_tr[r] for r in W_tr})
        wd = T.weekday_of(rec, test_rec)
        W_fill = W_te.interpolate(limit_area="inside")
        f = hidden_feats(vis)
        for tgt in EP.TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            trn, tst = prod[tgt]
            recs = [r for r in W_tr if tgt in W_tr[r].columns]
            msk = T.build_hidden_masked(W_all, rec, prof, recs, tgt, vis, 2)
            tst_f = hidden_rows(W_fill, tgt, vis, prof, wd, with_target=False)
            ctx = {"prod": (trn, tst), "fill": (trn, tst_f), "mask2": (pd.concat([trn, msk]), tst),
                   "mask2f": (pd.concat([trn, msk]), tst_f)}
            nan_te = tst.reindex(bt.index)[f].isna().mean().mean()
            for k, (tr_, te_) in ctx.items():
                Xte = te_.reindex(bt.index)[f].values.astype("float32")
                ps = [np.clip(np.expm1(predict(m, tr_[f].values.astype("float32"), np.log1p(tr_.y.values).astype("float32"),
                                               Xte)), 0, None) for m in ms.values()]
                s = np.abs(0.5 * ps[0] + 0.5 * ps[1] - bt.y.values).sum() / den
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
                print(f"  {name:5s} {tgt} {k:7s} {s:.4f}  (test NaN share {nan_te:.2f}, masked rows {len(msk)}, "
                      f"{time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "logs" / "hidden_shape.csv", index=False)
    P = R.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    print(P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("A", "E", "D", "Sat19"))
