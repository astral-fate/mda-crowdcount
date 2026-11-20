"""G39: two DIVERSE hidden-camera members from the literature (research report 2026-11-07), as fixed-weight blend members.
  cp_k    camera x day x minute CP decomposition (rank k, EM-ALS over missing cells, log1p): the hidden camera's
          daily SHAPE comes from its own other days, the test day's timing from the other cameras (LATC/LETC family,
          arXiv 2210.11780). Grid = minutes 660..1274; recordings outside the grid are dropped.
  ridge_t multi-donor ridge whose weights vary smoothly with clock time (donors x 6 B-spline bases of minute),
          trained on other days (IGNNK paper: simple pooled-neighbour regression is within 0-17% of GNN kriging).
Scored alone and as 50/50 members with production (TabPFN v2 .5 + latest .5), on rehearsals A, E (Fri 09-11 B/G),
D (Sat 09-12 B/G), Sat19 (real Saturday B/G fold).  Fixed weights; nothing is tuned on these scores.
  python experiments/exp_hidden_diverse.py [A E D Sat19]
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
from exp_perday_median import regressor, predict  # noqa: E402
from exp_d_specialist import tables  # noqa: E402
from common import ALL_CAMS  # noqa: E402

GRID = np.arange(660, 1275)


def tensor(W_all):
    days = [r for r, w in W_all.items() if w.index.min() < 1200 and w.index.max() > 700]
    X = np.full((len(ALL_CAMS), len(days), len(GRID)), np.nan)
    for j, r in enumerate(days):
        w = W_all[r].reindex(GRID)
        for i, c in enumerate(ALL_CAMS):
            if c in w.columns:
                X[i, j] = np.log1p(w[c].values)
    return X, days


def cp_em(X, k, iters=60, seed=0):
    """CP-ALS with EM imputation of missing cells; returns the full reconstruction."""
    rng = np.random.default_rng(seed)
    M = ~np.isnan(X)
    mu = np.nanmean(X, axis=(1, 2), keepdims=True)              # per-camera mean as the starting fill
    mu = np.where(np.isnan(mu), np.nanmean(X), mu)
    Y = np.where(M, X, np.broadcast_to(mu, X.shape))
    A, B, C = (rng.normal(0, 0.1, (n, k)) + 1 for n in X.shape)
    for _ in range(iters):
        for mode in range(3):
            if mode == 0:
                Z = np.einsum("jr,tr->jtr", B, C).reshape(-1, k); A = np.linalg.lstsq(Z, Y.reshape(X.shape[0], -1).T, rcond=None)[0].T
            elif mode == 1:
                Z = np.einsum("ir,tr->itr", A, C).reshape(-1, k)
                B = np.linalg.lstsq(Z, Y.transpose(0, 2, 1).reshape(-1, X.shape[1]), rcond=None)[0].T
            else:
                Z = np.einsum("ir,jr->ijr", A, B).reshape(-1, k)
                C = np.linalg.lstsq(Z, Y.reshape(-1, X.shape[2]), rcond=None)[0].T
        R = np.einsum("ir,jr,tr->ijt", A, B, C)
        Y = np.where(M, X, R)
    return R


def bspline_basis(t, n=6):
    knots = np.linspace(GRID[0], GRID[-1], n)
    width = knots[1] - knots[0]
    return np.stack([np.clip(1 - np.abs(t - c) / width, 0, None) for c in knots], 1)   # hat functions


def ridge_t(W_tr, W_te, tgt, vis, alpha=10.0):
    def design(w):
        w = w.reindex(GRID)
        D = np.stack([np.log1p(w[c].interpolate(limit_area="inside").values) if c in w.columns else np.full(len(GRID), np.nan)
                      for c in vis], 1)
        return D
    Xs, ys = [], []
    for r, w in W_tr.items():
        if tgt not in w.columns:
            continue
        D = design(w); y = np.log1p(w.reindex(GRID)[tgt].values)
        Xs.append(D); ys.append(y)
    D = np.vstack(Xs); y = np.concatenate(ys)
    med = np.nanmedian(D, 0)
    Bt = np.tile(bspline_basis(GRID), (len(Xs), 1))
    def feat(Dm, Bm):
        Dm = np.where(np.isnan(Dm), med, Dm)
        return np.hstack([Bm, (Dm[:, :, None] * Bm[:, None, :]).reshape(len(Dm), -1)])
    ok = ~np.isnan(y)
    F = feat(D, Bt)[ok]
    mF, sF = F.mean(0), F.std(0) + 1e-6
    Fz = (F - mF) / sF
    w = np.linalg.solve(Fz.T @ Fz + alpha * np.eye(Fz.shape[1]), Fz.T @ (y[ok] - y[ok].mean()))
    Ft = (feat(design(W_te), bspline_basis(GRID)) - mF) / sF
    return pd.Series(np.expm1(Ft @ w + y[ok].mean()), index=GRID)


def main(names=("A", "E", "D", "Sat19")):
    import torch
    ms = {"v2": regressor("v2"), "latest": regressor("latest")}
    rows, t0 = [], time.time()
    for name in names:
        prod, _, _, b, vis = EP.build(name)
        raw, test_rec, _ = EP.REH[name]
        W_tr, W_te, rec = tables(raw, test_rec)
        W_te = W_te.drop(columns=[c for c in EP.TGTS if c in W_te.columns])
        X, days = tensor({**W_tr, test_rec: W_te})
        j = days.index(test_rec)
        recon = {k: cp_em(X, k) for k in (2, 3, 4)}
        f = hidden_feats(vis)
        for tgt in EP.TGTS:
            bt = b[b.cam == tgt].set_index("tod")
            den = np.abs(bt.ref - bt.y).sum()
            sc = lambda p: float(np.abs(np.asarray(p) - bt.y.values).sum() / den)
            trn, tst = prod[tgt]
            Xte = tst.reindex(bt.index)[f].values.astype("float32")
            ps = [np.clip(np.expm1(predict(m, trn[f].values.astype("float32"), np.log1p(trn.y.values).astype("float32"), Xte)),
                          0, None) for m in ms.values()]
            prodp = 0.5 * ps[0] + 0.5 * ps[1]
            cand = {f"cp{k}": pd.Series(np.clip(np.expm1(R[ALL_CAMS.index(tgt), j]), 0, None), index=GRID).reindex(bt.index).values
                    for k, R in recon.items()}
            cand["ridge_t"] = np.clip(ridge_t(W_tr, W_te, tgt, [c for c in vis if c in ALL_CAMS]).reindex(bt.index).values, 0, None)
            res = {"prod": sc(prodp)}
            for k, p in cand.items():
                p = np.where(np.isnan(p), prodp, p)
                res[k] = sc(p)
                res[f"prod+{k}"] = sc(0.5 * prodp + 0.5 * p)
            res["prod+cp3+ridge_t"] = sc((prodp + np.where(np.isnan(cand["cp3"]), prodp, cand["cp3"]) +
                                          np.where(np.isnan(cand["ridge_t"]), prodp, cand["ridge_t"])) / 3)
            for k, s in res.items():
                rows.append(dict(rehearsal=name, cam=tgt, variant=k, score=s))
            print(f"  {name:5s} {tgt} " + " ".join(f"{k} {s:.3f}" for k, s in res.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()
        R_ = pd.DataFrame(rows)
        R_.to_csv(ROOT / "logs" / "hidden_diverse.csv", index=False)
    P = R_.pivot_table(index="variant", columns=["rehearsal", "cam"], values="score")
    P["mean"] = P.mean(axis=1)
    P["wins"] = (P.drop(columns="mean").lt(P.drop(columns="mean").loc["prod"], axis=1)).sum(axis=1)
    print(P.round(3).sort_values("mean").to_string())


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("A", "E", "D", "Sat19"))
