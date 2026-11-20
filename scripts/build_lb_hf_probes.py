"""Leaderboard probes for FRIDAY hidden-future at the post-prayer origins (12:16 Jumu'ah, 15:55 Asr+12, 18:33
Maghrib+11), where camera B/G's hidden predictions jump 2-4x across the 30-min blackout but the causal hidden-future
model (rows up to the origin only) stays flat. Board feedback is allowed (user decision 2026-11-08); the model inputs
are unchanged, so the forecast-time rule is untouched. Base = v54 (0.701). Never select an lbh_* file as a final.
  lbh_<cam>_post_up : those 3 windows x1.30      lbh_<cam>_post_dn : x0.85
  python scripts/build_lb_hf_probes.py
"""
import subprocess, sys
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
SUB, FRI, POST = ROOT / "submissions", "20260918_1100", (736, 955, 1113)   # 12:16, 15:55, 18:33


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)
    for cam in ("cam_B", "cam_G"):
        m = (h.recording == FRI) & (h.kind == "hidden-future") & (h.unit == cam) & h.now_minute_of_day.isin(POST)
        for tag, s in (("up", 1.30), ("dn", 0.85)):
            name = f"lbh_{cam[-1]}_post_{tag}"
            p = base.copy(); p[m] = base[m] * s
            p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
            cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
            cfg.update(name=name, built_by="scripts/build_lb_hf_probes.py",
                       submit={"message": f"LB PROBE (never a final): v54 with Friday hidden-future {cam} at 12:16/15:55/18:33 x{s}"})
            yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
            (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
            ok = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True).returncode == 0
            print(f"{name}: {int(m.sum())} rows x{s}, mean {base[m].mean():.1f} -> {p[m].mean():.1f}, check {'ok' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
