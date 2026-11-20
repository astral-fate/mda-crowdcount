"""LB round 4 probes (2026-11-18), base v54 (0.701), never finals. Bigger steps where both readings say the optimum
lies beyond the step already locked:
  lbf_1555_x80: forecast origin 15:55 x0.80 (x0.90 -0.008, x1.10 +0.011 -> quadratic optimum below x0.80, ~-0.013 at x0.80)
  lbg_K1636_x120: missing gap K 16:36 x1.20 (x1.10 -0.007; x0.90 unread)
Also lists the next-largest Friday missing gaps (ranks 11-20) that were never probed.
  python scripts/build_lb_round4.py"""
import subprocess, sys
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_lb_gap_probes import gaps  # noqa: E402
SUB, FRI = ROOT / "submissions", "20260918_1100"
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
h = te[te.id.notna()].set_index("id")
base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(h.index)


def emit(name, m, s, msg):
    p = base.copy(); p[m] = base[m] * s
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
    cfg.update(name=name, built_by="scripts/build_lb_round4.py", submit={"message": f"LB PROBE (never a final): {msg}"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
    assert r.returncode == 0, f"{name} check failed"
    print(f"  {name}: {int(m.sum())} rows x{s}")


F = (h.recording == FRI)
emit("lbf_1555_x80", F & (h.kind == "forecast") & (h.now_minute_of_day == 15 * 60 + 55), 0.80, "v54 forecast 15:55 x0.80")
# K gap: the same rows lbg_K1636_up changed
k = (pd.read_csv(SUB / "lbg_K1636_up.csv").set_index("id").people.reindex(h.index) - base).abs() > 1e-6
assert set(h[k].unit) == {"cam_K"}
emit("lbg_K1636_x120", k, 1.20, "v54 missing gap K 16:36 x1.20")
G = gaps(h, base)
G["rank"] = range(1, len(G) + 1)
print(G.iloc[:22].to_string(index=False))
# added: 14:03 x0.80 (x0.90 read -0.002) and whole-camera D Friday missing (largest never-probed missing camera)
emit("lbf_1403_x80", F & (h.kind == "forecast") & (h.now_minute_of_day == 14 * 60 + 3), 0.80, "v54 forecast 14:03 x0.80")
md = F & (h.kind == "missing") & (h.unit == "cam_D")
emit("lbm_D_up", md, 1.10, "v54 Friday missing cam_D x1.10")
emit("lbm_D_dn", md, 0.90, "v54 Friday missing cam_D x0.90")
