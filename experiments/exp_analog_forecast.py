"""G43: SEASONAL-RATIO forecaster (research report idea 6; 'Seasonal Naive remains a strong baseline' for footfall
sensors, arXiv 2609.16415). No training on our rows, so nothing to overfit:
    pred(c, now + h) = last value at now x P_c(now + h) / P_c(now)
P_c = camera c's typical curve = median over OTHER days (never the scored day) of its 15-min centred rolling median,
by clock minute. Variants: clock profile; plaza profile (sum of cameras A-H) for cameras with too few days.
Scored on the bank's forecast rows alone and as a fixed 1/5 member with the v22fm recipe (pre-registered weight).
Offline forecast rankings are unreliable (G29-G37), so a pass here only earns a public probe, not a final slot.
  python experiments/exp_analog_forecast.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load, wide  # noqa: E402

SRC = {"A": "20260911_1100", "C": "20260911_1100", "E": "20260911_1100",
       "B": "20260912_1100", "D": "20260912_1100", "F": "20260912_1100"}


def profiles(W, exclude):
    """camera -> Series by minute: median over other days of the 15-min rolling median."""
    out = {}
    cams = sorted({c for r, w in W.items() if r != exclude for c in w.columns})
    for c in cams:
        curves = [w[c].reindex(range(600, 1320)).rolling(15, center=True, min_periods=5).median()
                  for r, w in W.items() if r != exclude and c in w.columns]
        if curves:
            out[c] = pd.concat(curves, axis=1).median(axis=1).interpolate(limit_direction="both")
    return out


def main():
    tr, te, rec = load()
    W = {**wide(tr, rec), **wide(te[te.id.isna()], rec)}
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[(b.kind == "forecast") & ~b["copy"].str.startswith("S")].dropna(subset=["y", "ref"]).copy()
    f["src"] = f["copy"].map(lambda c: SRC.get(c, c))
    f["analog"] = np.nan
    for src, g in f.groupby("src"):
        P = profiles(W, src)
        num = np.array([P[c].get(int(t), np.nan) if c in P else np.nan for c, t in zip(g.cam, g.tod)])
        den = np.array([P[c].get(int(n), np.nan) if c in P else np.nan for c, n in zip(g.cam, g.now)])
        ratio = np.clip(num / np.maximum(den, 1e-6), 0.5, 2.0)
        f.loc[g.index, "analog"] = g.ref.values * np.where(np.isnan(ratio), 1.0, ratio)
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    f["v22fm"] = .10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2
    f["v22fm+analog"] = 0.8 * f.v22fm + 0.2 * f.analog

    def score(p, m=None):
        g = f if m is None else f[m]
        d = pd.DataFrame({"src": g.src, "copy": g["copy"], "e": (p[g.index] - g.y).abs(), "r": (g.ref - g.y).abs()})
        k = d.groupby(["src", "copy"])[["e", "r"]].sum()
        per = (k.e / k.r).groupby(level="src").mean()
        return round(float(per.mean()), 4), per.round(3).to_dict()

    for col in ["analog", "v22fm", "v22fm+analog", "tabpfn_v2", "gbm"]:
        s, per = score(f[col])
        print(f"{col:14s} {s:.4f}  per source day {per}")
    print("error correlation with v22fm (bank, per row):",
          {c: round(float(np.corrcoef((f[c] - f.y), (f.v22fm - f.y))[0, 1]), 3) for c in ["analog", "zs3" if False else "tabpfn_v2", "gbm"]})
    f[["copy", "cam", "now", "h", "analog"]].to_pickle(ROOT / "logs" / "analog_forecast_bank.pkl")


if __name__ == "__main__":
    main()
