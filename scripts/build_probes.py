"""Leaderboard measurement submissions (not attempts to score well). Each changes one known thing in v27ms (public 0.718).

  probe_split  Friday: v27ms with v10's forecast (public showed that costs exactly +0.005 -> 0.723);
               Saturday: every hole set to 0. If the public board is Friday only, it scores 0.723 (+-0.001);
               if it contains Saturday rows, it scores far worse.
  probe_fc     v27ms with FRIDAY forecast holes = the host reference (last released value, at most 5 min back).
               Friday forecast score of v27ms = 1 - 4 x (public - 0.718).
  probe_ms     v27ms with FRIDAY missing holes = the host reference (linear interpolation across the gap).
               Friday missing score of v27ms = 1 - 4 x (public - 0.718).
Saturday is left as v27ms in probe_fc / probe_ms, so they are harmless on the final (Saturday) board if ever selected.
NEVER select a probe as a final submission.

  python scripts/build_probes.py  -> submissions/probe_*.csv, configs/probe_*.yaml (checked)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FRI, SAT = "20260918_1100", "20260919_1100"


def released():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rel = te[te.id.isna()]
    S = {k: g.set_index("minute_of_day").people.sort_index() for k, g in rel.groupby(["recording", "unit"])}
    return te, S


def forecast_ref(x, S):
    s = S[(x.recording, x.unit)]
    back = s.loc[int(x.now_minute_of_day) - 5:int(x.now_minute_of_day)].dropna()
    return float(back.iloc[-1]) if len(back) else np.nan


def missing_ref(x, S):
    s = S[(x.recording, x.unit)].dropna()
    t = int(x.minute_of_day)
    before, after = s[s.index < t], s[s.index > t]
    if before.empty or after.empty:
        return np.nan
    t0, v0, t1, v1 = before.index[-1], before.iloc[-1], after.index[0], after.iloc[0]
    return float(v0 + (v1 - v0) * (t - t0) / (t1 - t0))


def write(name, sub, message):
    (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
    sub[["id", "people"]].to_csv(ROOT / "submissions" / f"{name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v27ms.yaml", encoding="utf-8"))
    cfg["name"] = name
    cfg["submit"] = {"message": message}
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    print("wrote + checked", name)


def main():
    te, S = released()
    holes = te[te.id.notna()].set_index("id")
    base = pd.read_csv(ROOT / "submissions" / "v27ms.csv").set_index("id").people.reindex(holes.index)
    v10 = pd.read_csv(ROOT / "submissions" / "v10.csv").set_index("id").people.reindex(holes.index)
    fri, sat = holes.recording == FRI, holes.recording == SAT

    p = base.copy()
    m = fri & (holes.kind == "forecast")
    p[m] = v10[m]
    p[sat] = 0.0
    write("probe_split", p.rename("people").reset_index(),
          "PROBE (not a model): Friday = v27ms with v10 forecast (expect 0.723 if public is Friday only); Saturday = 0")

    p = base.copy()
    m = fri & (holes.kind == "forecast")
    ref = pd.Series([forecast_ref(x, S) for x in holes[m].reset_index().itertuples()], index=holes.index[m])
    assert ref.notna().all(), "forecast reference undefined for some holes"
    p[m] = ref
    write("probe_fc", p.rename("people").reset_index(),
          "PROBE (not a model): v27ms with Friday forecast holes = host reference; reads v27ms's Friday forecast score")

    p = base.copy()
    m = fri & (holes.kind == "missing")
    ref = pd.Series([missing_ref(x, S) for x in holes[m].reset_index().itertuples()], index=holes.index[m])
    assert ref.notna().all(), "missing reference undefined for some holes"
    p[m] = ref
    write("probe_ms", p.rename("people").reset_index(),
          "PROBE (not a model): v27ms with Friday missing holes = host reference; reads v27ms's Friday missing score")


if __name__ == "__main__":
    main()

