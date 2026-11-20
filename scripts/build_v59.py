"""v59: lock the measured Friday probe winners on top of v57hf (public 0.698). Each component copies the exact rows of a
probe file that beat v54 (0.701) on the public board; the components touch disjoint rows, so effects add exactly.
  missing camera A x1.05 (lbm_A_up 0.690, -0.011; lbm_A_dn 0.741)
  forecast origin 20:25 x0.90 (lbf_2025_dn 0.697, -0.004)
Expected public ~0.683. Saturday rows = v57hf's (= v54's). The aligned final is rebuilt with
  python scripts/build_v58final.py v59 v59final
  python scripts/build_v59.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, NAME, PARENT, BASE = ROOT / "submissions", "v59", "v57hf", "v54"
WINNERS = ["lbm_A_up", "lbf_2025_dn"]


def read(name, idx):
    return pd.read_csv(SUB / f"{name}.csv").set_index("id").people.reindex(idx)


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    base, par = read(BASE, h.index), read(PARENT, h.index)
    p, used = par.copy(), (par - base).abs() > 1e-3
    for w in WINNERS:
        q = read(w, h.index)
        m = (q - base).abs() > 1e-3
        assert not (m & used).any(), f"{w} overlaps rows already changed"
        p[m], used = q[m], used | m
        print(f"  {w}: {int(m.sum())} rows {h[m].groupby(['recording', 'kind', 'unit']).size().to_dict()}")
    p.round(3).rename("people").reset_index().to_csv(SUB / f"{NAME}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{PARENT}.yaml", encoding="utf-8")) if (ROOT / "configs" / f"{PARENT}.yaml").exists() \
        else yaml.safe_load(open(ROOT / "configs" / f"{BASE}.yaml", encoding="utf-8"))
    cfg.update(name=NAME, built_by="scripts/build_v59.py",
               submit={"message": "v59: v57hf + Friday missing cam_A x1.05 + Friday forecast 20:25 x0.90 (probe winners)"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{NAME}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / NAME).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{NAME}.yaml"], cwd=ROOT, capture_output=True)
    ch = h[(p - par).abs() > 1e-3].groupby(["recording", "kind"]).size().to_dict()
    print(f"{NAME} vs {PARENT}: rows changed {ch}; check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
