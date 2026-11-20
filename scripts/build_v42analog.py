"""v42an / v42ansat: forecast blend with the ZERO-SHOT slot (.375 = zero-shot Chronos-2 + TimesFM-2.5 + Moirai-2,
real-hole score 1.04 from probe_fc_zs) replaced by the SEASONAL-RATIO forecaster (G43; offline zs slot -> analog
0.633 -> 0.579, better on 4/4 source days; no training on our rows).
    analog(c, now + h) = last released value of c at or before now x P_c(now + h) / P_c(now)
P_c = median over the OTHER recordings (never the scored day) of camera c's 15-min centred rolling median, by clock
minute; ratio clipped to [0.5, 2]. Uses only rows <= now of the scored day (rule-safe for forecast holes).
    forecast_new = forecast_parent + 0.375 x (analog - zero_shot_mean)      (both test days)
  v42an    parent v36shr  (public test: Friday forecast change only is visible)
  v42ansat parent v37sat  (final-pick candidate if v42an wins on the board)
  python scripts/build_v42analog.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / p))
from common import load, wide  # noqa: E402
from build_fc_probes import zero_shot_mean  # noqa: E402

SUB = ROOT / "submissions"


def profiles(W, exclude):
    out = {}
    for c in sorted({c for r, w in W.items() if r != exclude for c in w.columns}):
        curves = [w[c].reindex(range(600, 1320)).rolling(15, center=True, min_periods=5).median()
                  for r, w in W.items() if r != exclude and c in w.columns]
        out[c] = pd.concat(curves, axis=1).median(axis=1).interpolate(limit_direction="both")
    return out


def analog(H, W_te, W_all):
    out = pd.Series(np.nan, index=H.index)
    for r, g in H.groupby("recording"):
        P = profiles(W_all, r)
        W = W_te[r]
        for (cam, now), gg in g.groupby(["unit", "now_minute_of_day"]):
            s = W[cam][W.index <= now].dropna()
            last = s.iloc[-1]
            den = P[cam].get(int(now), np.nan)
            num = np.array([P[cam].get(int(t), np.nan) for t in gg.minute_of_day])
            ratio = np.clip(num / max(den, 1e-6), 0.5, 2.0)
            out[gg.index] = last * np.where(np.isnan(ratio), 1.0, ratio)
    return out


def main():
    tr, te, rec = load()
    W_te = wide(te[te.id.isna()], rec)
    W_all = {**wide(tr, rec), **W_te}
    holes = te[te.id.notna()].set_index("id")
    H = holes[holes.kind == "forecast"]
    an = analog(H, W_te, W_all)
    zs = zero_shot_mean(H.reset_index()).set_axis(H.index)
    assert an.notna().all() and zs.notna().all()
    cache = ROOT / "data" / "cache" / "v42_analog_rows.csv"
    pd.DataFrame({"id": H.index, "analog": an.values, "zero_shot": zs.values}).to_csv(cache, index=False)
    for name, parent in (("v42an", "v36shr"), ("v42ansat", "v37sat")):
        p = pd.read_csv(SUB / f"{parent}.csv").set_index("id").people.reindex(holes.index)
        q = p.copy()
        q[H.index] = p[H.index] + 0.375 * (an - zs)
        q = q.clip(lower=0).round(3)
        q.rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
        cfg = yaml.safe_load(open(ROOT / "configs" / f"{parent}.yaml", encoding="utf-8"))
        msg = (f"{name}: {parent} with the forecast zero-shot slot (.375) replaced by a seasonal-ratio forecaster "
               f"(last value x other-day camera curve ratio; G43){'; FINAL-PICK CANDIDATE' if name.endswith('sat') else ''}")
        cfg.update(name=name, built_by="scripts/build_v42analog.py", submit={"message": msg})
        yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
        (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT,
                           capture_output=True, text=True)
        d = (q - p).abs() > 1e-3
        stray = int((d & (holes.kind != "forecast")).sum())
        print(f"{name}: {int(d.sum())} forecast rows changed (Fri {int((d & (holes.recording == '20260918_1100')).sum())}, "
              f"Sat {int((d & (holes.recording == '20260919_1100')).sum())}), stray {stray}, mean |shift| "
              f"{(q - p)[d].abs().mean():.2f} people, check {'ok' if r.returncode == 0 else 'FAILED'}")
        assert stray == 0 and r.returncode == 0
    print("zero-shot vs analog on real holes: mean", round(zs.mean(), 1), round(an.mean(), 1),
          "| corr", round(float(np.corrcoef(zs, an)[0, 1]), 3))


if __name__ == "__main__":
    main()
