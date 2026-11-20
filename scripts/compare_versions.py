"""Every submitted / candidate version scored on the same validation data, next to its public score.

Validation = the 4-day bank (data/cache/bank.pkl): 2 real test days (cv2 folds: the test days' own released rows,
every camera; the primary proxy) + 2 replica days (training days masked with the real test layout). Each version's
BLEND RECIPE is applied to the same base-model predictions; gates are refit leave-one-day-out (fit on 3 days, scored
on the 4th) so no version is scored on days it was tuned on. Caveat: v9-v12 ran on older base models, which this does
not capture (v10 and v11 differ only in base models, so they coincide here).
  python scripts/compare_versions.py  -> docs/version_comparison.md, docs/eda/version_comparison.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for p in ("scripts", "src", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import exp_missing_noise as N  # noqa: E402
import expert as X  # noqa: E402

DAYS = X.DAYS
TEST, REPL = DAYS[2:], DAYS[:2]
KINDS = ["forecast", "hidden", "hidden-future", "missing"]


def lvl_bins(g):
    return g.cam_grp + "|" + pd.cut(g.ref, [-1, 40, 150, 1e9], labels=["lo", "mid", "hi"]).astype(str)


def gate_lodo(g, cols, binfn, fallback):
    """weights per bin fit on the 3 other days; bins with < 30 training rows use the fold's group / global weights."""
    P, y, bn, day, grp = g[cols].values, g.y.values, binfn(g).values, g.day.values, g.cam_grp.values
    pred = np.full(len(g), np.nan)
    for d in DAYS:
        te = day == d
        if not te.any():
            continue
        tr = ~te
        wg = X.fit_weights(P[tr], y[tr])
        for k in np.unique(bn[te]):
            mtr, mte = tr & (bn == k), te & (bn == k)
            if mtr.sum() >= 30:
                w = X.fit_weights(P[mtr], y[mtr])
            elif fallback == "group":
                gg = tr & (grp == grp[mte][0])
                w = X.fit_weights(P[gg], y[gg])
            else:
                w = wg
            pred[mte] = P[mte] @ w
    return pred


FC_GATE = ("gate", ["gbm", "chronos", "tabpfn_v2_mask", "tabpfn_latest"], lvl_bins, "global")
MS_GROUP = ("gate", ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms_ft"], lambda g: g.cam_grp, "group")
MS_NOISE = ("gate", ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms_ft", "ref"], lambda g: N.bins(g, "noise"), "group")
V10 = {"forecast": {"gbm": .1, "chronos": .5, "tabpfn_v2": .4}, "hidden": {"tabpfn_v2": .5, "tabpfn_latest": .5},
       "hidden-future": {"gbm": 1 / 3, "tabpfn_v2": 1 / 3, "tabpfn_latest": 1 / 3},
       "missing": {"gbm": .6, "tabpfn_v2": .2, "tabpfn_latest": .2}}
V13H, V13HF = {"tabpfn_latest": .8, "tabpfn_v2": .1, "gbm_mask": .1}, {"gbm_mask": .9, "tabpfn_latest": .1}
V18 = {"forecast": FC_GATE, "hidden": V10["hidden"],
       "hidden-future": {"gbm_mask": 1 / 3, "tabpfn_v2": 1 / 3, "tabpfn_latest": 1 / 3}, "missing": MS_GROUP}
VERSIONS = {  # name: (public score or None, recipe per kind, one-line description)
    "v9": (0.752, {**V10, "forecast": {"gbm": .5, "chronos": .5}, "missing": {"gbm": 1.0}},
           "GBM + Chronos 50/50 forecast, TabPFN hidden"),
    "v10": (0.728, V10, "+ TabPFN in forecast and missing"),
    "v11": (0.730, V10, "= v10 recipe (5-bag TabPFN, smoothed labels)"),
    "v12": (0.745, {"forecast": {"tabpfn_v2_mask": .9, "tabpfn_latest": .1}, "hidden": V13H, "hidden-future": V13HF,
                    "missing": {"gbm": .5, "tabpfn_latest": .2, "chronos_ms": .3}}, "dropped Chronos from forecast"),
    "v16full": (0.737, {"forecast": FC_GATE, "hidden": V13H, "hidden-future": V13HF, "missing": MS_GROUP},
                "forecast + missing gates, v13 hidden weights"),
    "v18": (None, V18, "gates + v10 hidden weights"),
    "v19": (None, {**V18, "missing": MS_NOISE}, "v18 + noise-aware missing gate"),
    "v20": (None, {**V18, "missing": MS_NOISE,
                   "hidden": {"tabpfn_v2": .3, "tabpfn_latest": .3, "chronos_hidden": .4}},
            "v19 + 0.4 cross-day Chronos hidden expert (B, G, D)"),
}


def frame():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl")
    m = N.missing_frame()
    nz = N.released_noise()
    m["noise"] = [nz.get((d, c), np.nan) for d, c in zip(m.day, m.cam)]
    B = pd.concat([b[b.kind != "missing"], m], ignore_index=True)
    ch = ROOT / "data" / "cache" / "chronos_hidden_ens_rows.pkl"  # cross-day Chronos hidden expert (B/G/D rows only)
    if ch.exists():
        B = B.merge(pd.read_pickle(ch).assign(kind="hidden"), on=["kind", "day", "cam", "tod"], how="left")
    need = {"forecast": ["gbm", "chronos", "tabpfn_v2", "tabpfn_v2_mask", "tabpfn_latest"],
            "hidden": ["tabpfn_v2", "tabpfn_latest", "gbm_mask"],
            "hidden-future": ["gbm", "gbm_mask", "tabpfn_v2", "tabpfn_latest"],
            "missing": ["gbm", "tabpfn_v2", "tabpfn_latest", "chronos_ms", "chronos_ms_ft", "ref"]}
    out = {}
    for k in KINDS:
        g = B[B.kind == k]
        ok = g[need[k]].notna().all(axis=1)
        out[k] = g[ok].reset_index(drop=True)
        print(f"{k:13s} rows {int(ok.sum())}/{len(g)} with every model", flush=True)
    return out


def predict(g, recipe):
    if isinstance(recipe, tuple):
        return gate_lodo(g, *recipe[1:])
    num, den = np.zeros(len(g)), np.zeros(len(g))
    for c, w in recipe.items():  # renormalised over the models a row has (as in production)
        x = g[c].values.astype(float) if c in g.columns else np.full(len(g), np.nan)
        ok = ~np.isnan(x)
        num[ok] += w * x[ok]; den[ok] += w
    return num / den


def main():
    F = frame()
    rows, kinds = [], {}
    for name, (pub, rec, desc) in VERSIONS.items():
        r = {"version": name, "what changed": desc, "public": pub}
        for sl, days in (("test days", TEST), ("replica days", REPL), ("all 4 days", DAYS)):
            ks = []
            for k in KINDS:
                g = F[k]
                p = predict(g, rec[k])
                m = g.day.isin(days).values
                ks.append(np.abs(p[m] - g.y.values[m]).sum() / g.refabs.values[m].sum())
                if sl == "test days":
                    kinds.setdefault(name, {})[k] = ks[-1]
            r[sl] = float(np.mean(ks))
        rows.append(r)
        print(name, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    T = pd.DataFrame(rows)
    K = pd.DataFrame(kinds).T
    # validation is easier than the leaderboard by a near-constant amount; v9 is excluded (it ran on older base models)
    cal = T[T.version.isin(["v10", "v11", "v12", "v16full"])]
    gap = cal.public - cal["test days"]
    T["estimated public"] = np.where(T.public.isna(), T["test days"] + gap.mean(), np.nan)
    print(f"public - validation gap: mean {gap.mean():.3f}, range {gap.min():.3f}-{gap.max():.3f}")

    # chart: validation (test days) vs public, per version
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(T))
    ax.plot(x, T["test days"], "o-", color="#1e88e5", lw=2, ms=8, label="validation: real test days, held out")
    ax.plot(x, T["all 4 days"], "s--", color="#90caf9", lw=1.5, ms=6, label="validation: all 4 days")
    pub = T.public.astype(float)
    ax.plot(x[pub.notna()], pub[pub.notna()], "D", color="#e53935", ms=8, label="public leaderboard")
    est = T["estimated public"]
    ax.plot(x[est.notna()], est[est.notna()], "D", mfc="white", mec="#e53935", mew=1.5, ms=8,
            label=f"estimated public (validation + {gap.mean():.2f})")
    for i, v in enumerate(T["test days"]):
        ax.annotate(f"{v:.3f}", (x[i], v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="0.25")
    for i, v in enumerate(pub.fillna(est)):
        if not np.isnan(v):
            ax.annotate(f"{v:.3f}", (x[i], v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="0.25")
    ax.set_xticks(x, T.version)
    ax.set_ylabel("score (lower is better)")
    ax.set_ylim(min(T["test days"]) - 0.02, max(pub.fillna(est)) + 0.02)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(ROOT / "docs" / "eda" / "version_comparison.png"); plt.close(fig)

    show = T.copy()
    for c in ("public", "estimated public", "test days", "replica days", "all 4 days"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    kd = K.reset_index().rename(columns={"index": "version"})
    for c in KINDS:
        kd[c] = kd[c].map(lambda v: f"{v:.3f}")
    md = ["# Version comparison on validation\n",
          "Generated by `scripts/compare_versions.py`. Score = mean over the four hole kinds of model error / host-reference "
          "error; **lower is better**, 1.0 = the host's simple baselines.\n",
          "How it is measured: every version's blending recipe is applied to the same saved predictions on 4 held-out "
          "days: the 2 real test days (each camera hidden or gapped in turn, using only that day's released rows; the "
          "best proxy for the leaderboard) and 2 replica days (training days cut with the exact test layout). Gates "
          "are refit with each day held out, so no version is scored on a day it was tuned on. v9-v12 originally ran "
          "on older base models, so their real scores were worse than shown here; v10 and v11 share a recipe.\n",
          "![version comparison](eda/version_comparison.png)\n",
          show.to_markdown(index=False), "\n",
          "## Per hole kind, real test days\n", kd.to_markdown(index=False), "\n"]
    (ROOT / "docs" / "version_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print(show.to_string(index=False)); print(kd.to_string(index=False))


if __name__ == "__main__":
    main()
