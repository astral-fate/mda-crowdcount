"""Leaderboard probes for the FRIDAY MISSING task, per busy camera (A, E, F carry most of the missing error: counts
~150-270 vs < 40 elsewhere). Base = v54 (0.701). Each file scales ONE camera's Friday missing predictions by x1.05 or
x0.95. Public-board feedback only (user decision 2026-11-08); never select an lbm_* file as a final.
  python scripts/build_lb_ms_probes.py
"""
import subprocess, sys
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    allm = (h.recording == FRI) & (h.kind == "missing")
    vol = base[allm].groupby(h[allm].unit).sum().sort_values(ascending=False)
    print("Friday missing predicted volume by camera (share):", (vol / vol.sum()).round(2).head(6).to_dict())
    for cam in ("cam_A", "cam_E", "cam_F"):
        m = allm & (h.unit == cam)
        for tag, s in (("up", 1.05), ("dn", 0.95)):
            name = f"lbm_{cam[-1]}_{tag}"
            p = base.copy(); p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_ms_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday missing {cam} x{s}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            ok = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True).returncode == 0
            print(f"{name}: {int(m.sum())} rows x{s}, mean {base[m].mean():.1f}, check {'ok' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
