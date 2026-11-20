"""Leaderboard probes for FRIDAY FORECAST, one origin at a time (user decision 2026-11-08: public-board feedback may be
used; the private board is Saturday-only, so these never change the final score).
Base = v54 (camera B per-block optimum on top of v47). Each file scales the forecast predictions of ONE Friday origin
(all its cameras, horizons 1-15) by x1.10 or x0.90. Origins do not share rows, so effects add exactly.
Reading: delta = public - score(v54). Keep the direction that lowers it per origin; fit the optimum from the two
readings plus the base, then combine all origins into one file.
Files: submissions/lbf_<HHMM>_<up|dn>.csv. Never select an lbf_* file as a final.
  python scripts/build_lb_fc_probes.py [step=0.10]
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"


def main(step=0.10):
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    F = (h.recording == FRI) & (h.kind == "forecast")
    rows = []
    for now in sorted(h[F].now_minute_of_day.unique()):
        m = F & (h.now_minute_of_day == now)
        hhmm = f"{int(now) // 60:02d}{int(now) % 60:02d}"
        for tag, s in (("up", 1 + step), ("dn", 1 - step)):
            name = f"lbf_{hhmm}_{tag}"
            p = base.copy()
            p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_fc_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday forecast origin {hhmm[:2]}:{hhmm[2:]} x{s:.2f}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
            assert r.returncode == 0, f"{name} check failed"
        rows.append(dict(origin=f"{hhmm[:2]}:{hhmm[2:]}", rows=int(m.sum()), people_sum=round(float(base[m].sum())),
                         share_of_volume=0.0))
    T = pd.DataFrame(rows)
    T["share_of_volume"] = (T.people_sum / T.people_sum.sum()).round(3)
    print(T.sort_values("people_sum", ascending=False).to_string(index=False))
    print(f"built {2 * len(T)} probe files (x{1 + step:.2f} / x{1 - step:.2f}), base v54; all checks ok")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.10)
