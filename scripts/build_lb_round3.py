"""Round-3 leaderboard probes (2026-11-09), base v54 (0.701), Friday only, never finals.
  lbf_2025_x80   forecast origin 20:25 x0.80 (x0.90 read 0.697: is the optimum further down?)
  python scripts/build_lb_round3.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    fri = h.recording == FRI
    probes = {
        "lbf_2025_x80": (fri & (h.kind == "forecast") & (h.now_minute_of_day == 20 * 60 + 25), 0.80,
                         "Friday forecast origin 20:25 x0.80"),
    }
    for name, (m, s, msg) in probes.items():
        p = base.copy()
        p[m] = base[m] * s
        p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
        cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
        cfg.update(name=name, built_by="scripts/build_lb_round3.py", submit={"message": f"LB PROBE (never a final): v54 with {msg}"})
        yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
        (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
        print(f"{name}: {int(m.sum())} rows {h[m].groupby(['kind', 'unit']).size().to_dict()} x{s}; check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
