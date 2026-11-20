"""Leaderboard probes for FRIDAY hidden camera B (user decision 2026-11-08: learning from public-board feedback is
allowed; the written rules forbid hand labelling / human prediction of test records, not leaderboard feedback).
They only change FRIDAY cam_B hidden rows, so they never affect the private (Saturday) board.

Base = v47 (public 0.712). Each file scales cam_B's Friday hidden predictions in ONE time block by x1.15 or x0.85.
Blocks do not share rows, so effects add exactly; the hidden kind is a quarter of the public score.
  block am   11:00-12:59  (before / around Jumu'ah)
  block pm   13:00-16:59
  block ev   17:00-21:14
Reading: delta = public - 0.712. In each block keep the direction that lowers the score; if both readings are >= 0.712,
the block is already about right. Next round: refine the winning directions (x1.075 / x1.30) or split blocks.
Files: submissions/lb_B_<block>_<up|dn>.csv (+ configs). Never select an lb_* file as a final.
  python scripts/build_lb_probes.py [cam_B|cam_G] [step, default 0.15; cam_G uses 0.30 (small counts)]
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"
BASE = "v54.csv"  # all probe rounds now share the v54 base (0.701)
BLOCKS = {"am": (660, 779), "pm": (780, 1019), "ev": (1020, 1274)}
SCALES = {"up": 1.15, "dn": 0.85}


def main(cam="cam_B", step=0.15):
    SC = {"up": 1 + step, "dn": 1 - step}
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / BASE).set_index("id").people.reindex(h.index)
    for b, (lo, hi) in BLOCKS.items():
        m = (h.recording == FRI) & (h.kind == "hidden") & (h.unit == cam) & h.minute_of_day.between(lo, hi)
        for tag, s in SC.items():
            name = f"lb_{cam[-1]}_{b}_{tag}"
            p = base.copy()
            p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday hidden {cam} in {lo//60:02d}:{lo%60:02d}-"
                                          f"{hi//60:02d}:{hi%60:02d} x{s}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT,
                               capture_output=True)
            print(f"{name}: {int(m.sum())} rows x{s}, mean level {base[m].mean():.1f} -> {p[m].mean():.1f}, "
                  f"check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cam_B", float(sys.argv[2]) if len(sys.argv) > 2 else 0.15)
