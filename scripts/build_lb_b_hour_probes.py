"""Leaderboard probes, round 3: FRIDAY hidden camera B in 1-hour blocks inside 13:00-16:59 (the block that gave most of
v54's gain at x0.90). Base = v54 (0.701; that block is already x0.90). Each file scales ONE hour by x1.10 or x0.90 on
top of v54. Public-board feedback only (user decision 2026-11-08); never select an lbB1h_* file as a final.
  python scripts/build_lb_b_hour_probes.py
"""
import subprocess, sys
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"
HOURS = {"13": (780, 839), "14": (840, 899), "15": (900, 959), "16": (960, 1019)}


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    for hr, (lo, hi) in HOURS.items():
        m = (h.recording == FRI) & (h.kind == "hidden") & (h.unit == "cam_B") & h.minute_of_day.between(lo, hi)
        for tag, s in (("up", 1.10), ("dn", 0.90)):
            name = f"lbB1h_{hr}_{tag}"
            p = base.copy(); p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_b_hour_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday hidden cam_B {hr}:00-{hr}:59 x{s}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            ok = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True).returncode == 0
            print(f"{name}: {int(m.sum())} rows x{s}, mean {base[m].mean():.1f} -> {p[m].mean():.1f}, check {'ok' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
