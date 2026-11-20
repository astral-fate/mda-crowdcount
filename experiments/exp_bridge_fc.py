"""G69 (2026-11-20): FORECAST "BRIDGE" — use the same recording's released rows AFTER the hole (allowed: data page
"Models may be trained on any released row, including rows after a gap's now; only the inputs used for that gap are
limited"; host answer in discussion 759254). Every real forecast hole asks for now+1..now+15 and the camera is released
again from now+31 (checked on test.csv: 83/83 Friday, 97/97 Saturday holes).

Per hole: a per-camera curve fitted on that recording's released series is evaluated at the hole's minutes. The curve's
inputs are the timestamp only; its parameters come from released rows on both sides (the rule's allowed case).
  bridge_lin   log-linear interpolation between a0 = median of the 3 released minutes up to now and
               a1 = median of the first 3 released minutes from now+31.
Blends with the current Saturday/Friday forecast blend (v22fm members from the bank): p = (1-w) v22fm + w bridge,
w in {0.25, 0.5, 0.75, 1}, plus a horizon ramp w(h) = h / 31 (the bridge counts more far from now).
Evaluation rows: bank_v2 forecast rows of the replica copies A-F (replica released tables) and the two test-day folds
(Fri 18 / Sat 19 released windows); for every hole the minutes now+1..now+30 are blanked before fitting (as on the real
test, so no hole minute or blackout minute is ever used).
PRE-REGISTERED (written before running): candidate = the best of the 5 blends on the mean over the 8 folds; it must beat
v22fm by > 0.01 on that mean AND on >= 6/8 folds (incl. both test-day folds). Then a Friday probe decides.
  python experiments/exp_bridge_fc.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ["A", "B", "C", "D", "E", "F", "20260918_1100", "20260919_1100"]


def released(copy):
    p = ROOT / "data" / ("raw" if copy.startswith("2026") else f"replica/{copy}/raw") / "test.csv"
    t = pd.read_csv(p)
    t = t[t.people.notna()]
    if copy.startswith("2026"):
        t = t[t.recording == copy]
    return {c: g.set_index("minute_of_day").people.sort_index() for c, g in t.groupby("unit")}


def bridge(s, now, hs):
    s = s[(s.index <= now) | (s.index > now + 30)]
    before, after = s[s.index <= now], s[s.index > now + 30]
    if len(before) == 0 or len(after) == 0:
        return None
    a0, a1 = np.log1p(before.iloc[-3:].median()), np.log1p(after.iloc[:3].median())
    t1 = after.index[:3].values.mean()
    t0 = before.index[-3:].values.mean()
    tt = now + np.asarray(hs, float)
    return np.expm1(a0 + (a1 - a0) * (tt - t0) / (t1 - t0))


def main():
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[(b.kind == "forecast") & b["copy"].isin(FOLDS)].dropna(subset=["y", "ref"]).copy()
    zs = b[["chronos_zs", "timesfm", "moirai"]].mean(1)
    b["v22fm"] = 0.10 * b.gbm + 0.125 * b.chronos + 0.375 * zs + 0.40 * b.tabpfn_v2
    b["bridge"] = np.nan
    for copy, g in b.groupby("copy"):
        S = released(copy)
        for (cam, now), gg in g.groupby(["cam", "now"]):
            if cam not in S:
                continue
            p = bridge(S[cam], int(now), gg.h.values)
            if p is not None:
                b.loc[gg.index, "bridge"] = p
    cov = b.bridge.notna().groupby(b["copy"]).mean()
    print("bridge coverage per fold:", cov.round(3).to_dict())
    b["bridge"] = b.bridge.fillna(b.v22fm)
    ramp = (b.h / 31.0).clip(0, 1)
    V = {"v22fm": b.v22fm, "bridge": b.bridge}
    for w in (0.25, 0.5, 0.75):
        V[f"w{w}"] = (1 - w) * b.v22fm + w * b.bridge
    V["ramp"] = (1 - ramp) * b.v22fm + ramp * b.bridge
    V["ramp2"] = (1 - ramp.pow(0.5)) * b.v22fm + ramp.pow(0.5) * b.bridge
    rows = []
    for copy, g in b.groupby("copy"):
        den = np.abs(g.ref - g.y).sum()
        rows.append({"fold": copy, "n": len(g), **{k: float(np.abs(v[g.index] - g.y).sum() / den) for k, v in V.items()}})
    R = pd.DataFrame(rows).set_index("fold").loc[FOLDS]
    print(R.round(4).to_string()); m = R.drop(columns="n").mean(); print(m.round(4).to_string())
    cands = ["bridge", "w0.25", "w0.5", "w0.75", "ramp"]
    best = min(cands, key=lambda k: m[k])
    d, w = m[best] - m.v22fm, int((R[best] < R.v22fm).sum())
    td = bool((R.loc[["20260918_1100", "20260919_1100"], best] < R.loc[["20260918_1100", "20260919_1100"], "v22fm"]).all())
    print(f"VERDICT G69 best={best} vs v22fm {d:+.4f}, better in {w}/8 folds, both test-day folds: {td} -> "
          + ("PASS" if d < -0.01 and w >= 6 and td else "FAIL"))
    R.to_csv(ROOT / "logs" / "bridge_fc.csv")


if __name__ == "__main__":
    main()
