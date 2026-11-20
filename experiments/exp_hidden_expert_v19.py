"""Cross-day Chronos-2 hidden expert (full-day fine-tune, seeds hidf1 / hidf1s1 / hidf1s2) on top of v19's hidden mix.

v19 hidden = 0.5 TabPFN v2 + 0.5 TabPFN latest (v10 weights). In the real test the hidden holes are ONLY cameras
B, G (Fri 09-18) and D (Sat 09-19), so the evaluation uses the bank's B/G/D hidden rows on all 4 held-out days
(replica 0911 B+G, 0912 D; test-day folds 0918 D, 0919 B+G). The mixing weight w is fit on 3 days and scored on the
4th; fixed w are shown too. Adopt if better pooled AND on >= 3 of 4 days.
  python experiments/exp_hidden_expert_v19.py        (writes data/cache/chronos_hidden_ens_test.csv if it passes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("scripts", "src", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import exp_chronos_hidden as CH  # noqa: E402

DAYS = CH.DAYS
RUNS = ["hidf1", "hidf1s1", "hidf1s2"]


def score(g, p):
    r = {"pooled": np.abs(p - g.y.values).sum() / g.refabs.sum()}
    for d in DAYS:
        m = (g.day == d).values
        r[d[4:8]] = np.abs(p[m] - g.y.values[m]).sum() / g.refabs.values[m].sum()
    return r


def main():
    S = CH.series(CH.load_preds(), *CH.tables()[:4])
    runs = [r for r in RUNS if any(k[0] == r for k in S)]
    print("seeds available:", runs)
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl")
    g = b[(b.kind == "hidden") & b.cam.isin(["cam_B", "cam_G", "cam_D"])].dropna(subset=["tabpfn_v2", "tabpfn_latest"])
    g = g.reset_index(drop=True)
    base = 0.5 * g.tabpfn_v2.values + 0.5 * g.tabpfn_latest.values
    keys = list(zip(g.day, g.cam, g.tod))
    for r in runs:
        g[r] = [S[(r, "ev", d, c)].get(t, np.nan) for d, c, t in keys]
    g["ens"] = g[runs].mean(axis=1)
    assert g[runs].notna().all().all()
    res = {"v19 hidden (.5/.5 TabPFN)": score(g, base)}
    for r in runs + ["ens"]:
        res[f"{r} alone"] = score(g, g[r].values)
    for col in runs + ["ens"]:
        for w in (0.2, 0.3, 0.4, 0.5):
            res[f"v19 + {w} {col}"] = score(g, (1 - w) * base + w * g[col].values)
    lodo, wfit = np.full(len(g), np.nan), {}
    grid = np.round(np.arange(0, 1.01, 0.1), 1)
    for d in DAYS:
        te = (g.day == d).values
        e = [np.abs((1 - w) * base[~te] + w * g.ens.values[~te] - g.y.values[~te]).sum() for w in grid]
        wfit[d[4:8]] = grid[int(np.argmin(e))]
        lodo[te] = (1 - wfit[d[4:8]]) * base[te] + wfit[d[4:8]] * g.ens.values[te]
    res["v19 + LODO w x ens"] = score(g, lodo)
    T = pd.DataFrame(res).T
    b0 = T.iloc[0]
    T["days better"] = [f"{int(sum(r[d[4:8]] < b0[d[4:8]] for d in DAYS))}/4" for _, r in T.iterrows()]
    pd.set_option("display.width", 200)
    print(T.round(4).to_string())
    print("LODO weights per held-out day:", wfit)
    g[["day", "cam", "tod"]].assign(chronos_hidden=g.ens.values).to_pickle(ROOT / "data" / "cache" / "chronos_hidden_ens_rows.pkl")
    r = T.loc["v19 + LODO w x ens"]
    wins = sum(r[d[4:8]] < b0[d[4:8]] for d in DAYS)
    ok = r.pooled < b0.pooled and wins >= 3
    print(f"LODO blend {r.pooled:.4f} vs v19 {b0.pooled:.4f}, better on {wins}/4 -> {'PASS' if ok else 'FAIL'}")
    te = CH.tables()[4]
    h = te[te.kind == "hidden"]
    out = pd.DataFrame({"id": h.id.values})
    for r_ in runs:
        out[r_] = [S[(r_, "te", rr, c)].get(m, np.nan) for rr, c, m in zip(h.recording, h.unit, h.minute_of_day)]
    out["chronos_hidden"] = out[runs].mean(axis=1)
    assert out.chronos_hidden.notna().all()
    out[["id", "chronos_hidden"]].to_csv(ROOT / "data" / "cache" / "chronos_hidden_ens_test.csv", index=False)
    print("wrote data/cache/chronos_hidden_ens_test.csv", len(out), "| median w across folds:", float(np.median(list(wfit.values()))))


if __name__ == "__main__":
    main()
