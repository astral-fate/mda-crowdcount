"""G47: CROSS-TEST-DAY transfer through cameras I-M (they exist only on the two test days, so the production hidden
model, trained mostly on days without them, barely uses them; yet on Saturday cam_B's level correlates 0.78 / 0.74 /
0.68 with J / K / L, more than with any camera A-H, and on Friday cam_D correlates 0.70 with L).
Rehearsal with cameras visible on BOTH test days (A, C, E, F, H), each pretended hidden on the destination day:
  prod     TabPFN v2 on the production context: all training days + the other test day, production features
  src      TabPFN v2 trained ONLY on the other test day (where I-M are present)
  prod+src5 production context + the other-test-day rows repeated 5x
  mix      0.5 prod + 0.5 src
Directions: Sat19 -> Fri18 and Fri18 -> Sat19. Cameras hidden on either test day (B, G on Fri; D on Sat) are never
used as inputs. Score = MAE / MAE of prod on the minutes where the target is released (lower = better than prod),
reported for the whole day and for >= 14:00 (when I-M exist).
  MDA_GPU=local python experiments/exp_im_transfer.py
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
from common import ALL_CAMS, load, plaza_profile, wide  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402

FRI, SAT = "20260918_1100", "20260919_1100"
NEVER = {"cam_B", "cam_G", "cam_D"}


def main():
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    m = regressor("v2")
    rows, t0 = [], time.time()
    for src, dst in ((SAT, FRI), (FRI, SAT)):
        for X in ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"]:
            vis = [c for c in ALL_CAMS if c != X and c not in NEVER and c in W_te[dst].columns and c in W_te[src].columns]
            f = hidden_feats(vis)
            W_all = {**W_tr, src: W_te[src], dst: W_te[dst]}
            recs_prod = [r for r in W_tr if X in W_tr[r].columns] + [src]
            prod_ctx = T.build_hidden(W_all, rec, prof, recs_prod, X, vis)
            src_ctx = prod_ctx[prod_ctx.rec == src]
            dte = hidden_rows(W_te[dst], X, vis, prof, T.weekday_of(rec, dst), with_target=True)
            dte = dte[dte.y.notna()]
            Xte = dte[f].values.astype("float32")
            fit = lambda c: np.clip(np.expm1(predict(m, c[f].values.astype("float32"), np.log1p(c.y.values).astype("float32"), Xte)), 0, None)
            P = {"prod": fit(prod_ctx), "src": fit(src_ctx)}
            P["mix"] = 0.5 * P["prod"] + 0.5 * P["src"]
            late = dte.index.values >= 840
            # level-matched: the other-day model contributes SHAPE only (rescaled to prod's afternoon mean)
            src_lvl = P["src"] * (P["prod"][late].mean() / max(P["src"][late].mean(), 1e-6))
            P["mix_lvl"] = 0.5 * P["prod"] + 0.5 * src_lvl
            for k, p in P.items():
                e = np.abs(p - dte.y.values)
                rows.append(dict(direction=f"{src[4:8]}->{dst[4:8]}", cam=X, variant=k, mae=e.mean(), mae_late=e[late].mean(),
                                 n_src=len(src_ctx), n_prod=len(prod_ctx)))
            base = rows[-4]["mae"]; base_l = rows[-4]["mae_late"]
            print(f"  {src[4:8]}->{dst[4:8]} {X}: " + " ".join(f"{r['variant']} {r['mae'] / base:.3f}/{r['mae_late'] / base_l:.3f}"
                  for r in rows[-4:]) + f"  (prod MAE {base:.2f}; src rows {len(src_ctx)}; {time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "logs" / "im_transfer_lvl.csv", index=False)
    b = R[R.variant == "prod"].set_index(["direction", "cam"])
    R["rel"] = R.apply(lambda r: r.mae / b.loc[(r.direction, r.cam), "mae"], axis=1)
    R["rel_late"] = R.apply(lambda r: r.mae_late / b.loc[(r.direction, r.cam), "mae_late"], axis=1)
    print("\nmean MAE relative to prod (whole day / from 14:00), and cells better than prod:")
    for (d, v), g in R.groupby(["direction", "variant"]):
        print(f"  {d} {v:10s} {g.rel.mean():.3f} / {g.rel_late.mean():.3f}   better on {int((g.rel < 1).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
