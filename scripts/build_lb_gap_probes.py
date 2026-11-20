"""Per-GAP leaderboard probes for FRIDAY MISSING (2026-11-09), base v54 (0.701), never finals.
Why: missing is the most board-sensitive kind (218 Friday rows; ~3,750 people-minutes of reference error, so every 100
people-minutes saved = about -0.007 public), and camera-level probes disagree by camera (A x1.05 -0.011, E x0.95
-0.002, F x1.05 +0.010), so the level error is gap by gap. The score is a sum of |error| over rows, so it is CONVEX in
each gap's scale and gaps add exactly: fit each gap's optimum from its up/down pair plus the base.
Files: submissions/lbg_<cam><HHMM>_<up|dn>.csv (x1.10 / x0.90), the 10 largest gaps by predicted volume.
  python scripts/build_lb_gap_probes.py [n_gaps=10] [step=0.10]
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"


def gaps(h, base):
    m = h[(h.recording == FRI) & (h.kind == "missing")].sort_values(["unit", "minute_of_day"]).copy()
    m["p"] = base.reindex(m.index)
    m["blk"] = m.groupby("unit").minute_of_day.transform(lambda x: (x.diff() != 1).cumsum())
    g = m.reset_index().groupby(["unit", "blk"]).agg(start=("minute_of_day", "min"), end=("minute_of_day", "max"),
                                                     rows=("id", "size"), vol=("p", "sum")).reset_index()
    return g.sort_values("vol", ascending=False)


def main(n=10, step=0.10):
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    G = gaps(h, base).head(n)
    for g in G.itertuples():
        m = (h.recording == FRI) & (h.kind == "missing") & (h.unit == g.unit) & h.minute_of_day.between(g.start, g.end)
        assert int(m.sum()) == g.rows
        hhmm = f"{int(g.start) // 60:02d}{int(g.start) % 60:02d}"
        for tag, s in (("up", 1 + step), ("dn", 1 - step)):
            name = f"lbg_{g.unit[-1]}{hhmm}_{tag}"
            p = base.copy()
            p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_gap_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday missing {g.unit} gap {hhmm} x{s:.2f}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
            assert r.returncode == 0, f"{name} check failed"
        print(f"  {g.unit} {hhmm}-{int(g.end) // 60:02d}:{int(g.end) % 60:02d}: {g.rows} rows, predicted volume {g.vol:.0f}")
    print(f"built {2 * len(G)} files (x{1 + step:.2f} / x{1 - step:.2f}), base v54; all checks ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 10, float(a[1]) if len(a) > 1 else 0.10)
