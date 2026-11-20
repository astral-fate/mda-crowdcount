"""Does a validation check agree with the leaderboard? (validation bank v2, docs/superpowers/specs/
2026-11-04-validation-bank-v2-design.md)

Rebuilds the 9 public recipes from saved model columns on data/cache/bank_v2.pkl and scores them per copy:
score = mean over the 4 hole kinds of sum|pred - y| / sum|ref - y| (lower is better; 1.0 = host reference).
Copies of the same source day are averaged first, then source days are averaged (the two real test days are their
own source days), so 3 copies of one training day do not outvote the test days.

  python scripts/backtest_validation.py   -> prints old (4-day) vs new check, writes logs/backtest_validation.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KINDS = ["forecast", "hidden", "hidden-future", "missing"]

FT = ("chronos",)
ZS = ("chronos_zs",)
FM4 = ("chronos", "chronos_zs", "timesfm", "moirai")
FM7 = FM4 + ("bolt", "moirai_large", "moirai_moe")
FM_V26 = FM4 + ("tirex", "toto", "chronos_mv")
HID = {"tabpfn_v2": 0.5, "tabpfn_latest": 0.5}
HF = {"gbm": 0.334, "tabpfn_v2": 0.333, "tabpfn_latest": 0.333}
MS_OLD = {"gbm": 0.6, "tabpfn_v2": 0.2, "tabpfn_latest": 0.2}
MS_NEW = {"gbm": 0.4, "tabpfn_latest": 0.4, "chronos_ms_ft": 0.2}


def _r(fm, f=(0.1, 0.5, 0.4), hidden=HID, missing=MS_OLD):
    return {"forecast": {"gbm": f[0], fm: f[1], "tabpfn_v2": f[2]}, "hidden": hidden, "hidden-future": HF,
            "missing": missing}


# weights copied from configs/<version>.yaml; the forecast "chronos" slot = row mean of the listed forecasters
RECIPES = {
    "v10": _r(FT),
    "v21zs": _r(ZS),
    "v21hx": _r(FT, hidden={"tabpfn_v2": 0.3, "tabpfn_latest": 0.3, "chronos_hidden": 0.4}),
    "v22fm": _r(FM4),
    "v23a": _r(FM7),
    "v23c": _r(FM4, f=(0.05, 0.65, 0.3)),
    "v26": _r(FM_V26),
    "v27ms": _r(FM4, missing=MS_NEW),
    "v28_23d": _r(FM4, f=(0.15, 0.35, 0.5), missing=MS_NEW),
}
PUBLIC = {"v10": 0.728, "v21zs": 0.734, "v21hx": 0.741, "v22fm": 0.723, "v23a": 0.730, "v23c": 0.735, "v26": 0.724,
          "v27ms": 0.718, "v28_23d": 0.718}
# one-change pairs of the public chain (parent, child); the pass bar uses those whose public gap is >= 0.005
PAIRS = [("v10", "v21zs"), ("v10", "v21hx"), ("v10", "v22fm"), ("v22fm", "v23a"), ("v22fm", "v23c"),
         ("v22fm", "v26"), ("v22fm", "v27ms"), ("v27ms", "v28_23d")]


def predict(g, recipe):
    """weighted blend, renormalised over the columns a row has (as production does); a tuple key is a model slot
    whose value is the row mean of its available columns."""
    out = np.full(len(g), np.nan)
    for k in KINDS:
        m = (g.kind == k).values
        if not m.any() or k not in recipe:
            continue
        num, den = np.zeros(m.sum()), np.zeros(m.sum())
        for c, w in recipe[k].items():
            cols = c if isinstance(c, tuple) else (c,)
            have = [x for x in cols if x in g.columns]
            if not have:
                continue
            with np.errstate(all="ignore"):
                x = np.nanmean(g.loc[m, have].values.astype(float), axis=1) if len(have) > 1 else g.loc[m, have[0]].values.astype(float)
            ok = ~np.isnan(x)
            num[ok] += w * x[ok]; den[ok] += w
        with np.errstate(all="ignore"):
            out[m] = num / den
    return out


def copy_scores(b, pred):
    """{copy: mean over kinds of sum|p - y| / sum|ref - y|}. The cohort is every row with truth AND reference;
    a missing prediction inside it raises (pandas sums would skip its error but keep its reference error)."""
    pred = np.asarray(pred, dtype=float)
    lab = b.y.notna().values & b.ref.notna().values
    miss = int((lab & np.isnan(pred)).sum())
    if miss:
        raise ValueError(f"missing predictions on {miss} labelled rows: refusing to score a partial candidate")
    d = pd.DataFrame({"copy": b["copy"].values[lab], "kind": b.kind.values[lab], "e": np.abs(pred - b.y.values)[lab],
                      "r": np.abs(b.ref.values - b.y.values)[lab]})
    k = d.groupby(["copy", "kind"])[["e", "r"]].sum()
    return (k.e / k.r).groupby(level="copy").mean()


def pooled(scores, src_of):
    s = pd.Series(scores)
    return float(s.groupby(s.index.map(src_of)).mean().mean())


def agreement(est, min_gap=0.005):
    """how many big public one-change pairs the estimate orders the same way, and the rank correlation."""
    est = pd.Series(est)
    pub = pd.Series(PUBLIC)
    big = [(a, c) for a, c in PAIRS if abs(PUBLIC[c] - PUBLIC[a]) >= min_gap and a in est and c in est]
    right = sum(np.sign(est[c] - est[a]) == np.sign(PUBLIC[c] - PUBLIC[a]) for a, c in big)
    common = est.index.intersection(pub.index)
    rho = float(pd.Series(est[common]).rank().corr(pub[common].rank()))
    return {"pairs_right": int(right), "pairs_total": len(big), "spearman": rho}


TEST = ["20260918_1100", "20260919_1100"]
CHECKS = {  # name -> copies used
    "test days only": TEST,
    "old: 4 days (A, B + test days)": TEST + ["A", "B"],
    "new: all copies": TEST + list("ABCDEF") + ["S1", "S2", "S3", "S4"],
    "new without short pieces": TEST + list("ABCDEF"),
}


def src_map(b):
    return b.drop_duplicates("copy").set_index("copy").src_day.to_dict()


def evaluate(b):
    """rows: recipe; columns: per-copy scores. v21hx is kept only where its expert column exists."""
    out = {}
    for name, rec in RECIPES.items():
        out[name] = copy_scores(b, predict(b, rec))
    return pd.DataFrame(out).T


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    S = evaluate(b)
    src = src_map(b)
    hx_days = set(b.loc[b.chronos_hidden.notna(), "copy"])
    rows, summary = [], []
    # one recipe set for every check, so checks differ only in the copies they use (v21hx needs its hidden expert on
    # every copy of every check, which only the test days and A/B have)
    all_copies = set().union(*CHECKS.values())
    names = [n for n in RECIPES if n != "v21hx" or all_copies <= hx_days]
    for check, copies in CHECKS.items():
        est = pd.Series({n: pooled(S.loc[n, copies], src) for n in names})
        a = agreement(est)
        gap = float((pd.Series(PUBLIC)[names] - est).mean())
        summary.append({"check": check, "copies": len(copies), "recipes": len(names), **a, "offset_to_public": gap})
        for n in names:
            rows.append({"check": check, "recipe": n, "estimate": est[n], "public": PUBLIC[n]})
    E = pd.DataFrame(rows)
    Sm = pd.DataFrame(summary)
    # noise floor: how much a recipe-vs-recipe difference moves between copies of the same source day
    noise = []
    for a_, c_ in PAIRS:
        d = S.loc[c_] - S.loc[a_]
        for sd in ("20260911_1100", "20260912_1100"):
            cs = [c for c in S.columns if src.get(c) == sd]
            noise.append({"pair": f"{a_}->{c_}", "source": sd, "min": d[cs].min(), "max": d[cs].max()})
    N = pd.DataFrame(noise)
    pd.set_option("display.width", 200)
    print(Sm.round(3).to_string(index=False))
    print()
    print(E.pivot(index="recipe", columns="check", values="estimate").reindex(list(RECIPES)).assign(
        public=pd.Series(PUBLIC)).round(4).to_string())
    print()
    print(S.round(3).to_string())
    print()
    print(N.round(4).to_string(index=False))
    out = ROOT / "logs"
    S.to_csv(out / "backtest_copy_scores.csv"); E.to_csv(out / "backtest_estimates.csv", index=False)
    Sm.to_csv(out / "backtest_summary.csv", index=False); N.to_csv(out / "backtest_noise.csv", index=False)
    return S, E, Sm, N


if __name__ == "__main__":
    main()
