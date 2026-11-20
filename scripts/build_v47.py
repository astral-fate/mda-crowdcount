"""v47: the two methods that won on the PUBLIC board (2026-11-07 decision probes), applied on BOTH days.
  dp_hid6  0.713 (-0.002): hidden = 0.7 x equal mean of six TabPFN generations + 0.3 ref   (Friday B, G)
  dp_hfgbm 0.714 (-0.001): hidden-future = 0.8 x GBM alone + 0.2 ref                       (Friday B, G)
Saturday already has both in v43gsat (camera D hidden = six generations, no shrink; D hidden-future = GBM alone,
no shrink: the shrinks hurt camera D on its rehearsals, G23). So:
  v47 = v43gsat Saturday rows + dp_hid6 Friday hidden rows + dp_hfgbm Friday hidden-future rows (+ v36shr elsewhere)
Expected public about 0.712 if the two Friday gains add up (they touch disjoint rows; earlier pairs were additive).
Every row is copied from an already-verified file, and the script checks that nothing else changed.
  python scripts/build_v47.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI, SAT = ROOT / "submissions", "20260918_1100", "20260919_1100"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    L = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)
    base, sat, hid6, hfg = L("v36shr"), L("v43gsat"), L("dp_hid6"), L("dp_hfgbm")
    p = base.copy()
    ms, mh, mf = h.recording == SAT, (h.recording == FRI) & (h.kind == "hidden"), (h.recording == FRI) & (h.kind == "hidden-future")
    p[ms], p[mh], p[mf] = sat[ms], hid6[mh], hfg[mf]
    for name, other, m in (("v43gsat", sat, ms), ("dp_hid6", hid6, mh), ("dp_hfgbm", hfg, mf)):
        assert np.abs(p[m] - other[m]).max() < 1e-9
        assert np.abs(other[~m] - base[~m]).max() < 1e-3 or name == "v43gsat", f"{name} changes rows outside its block"
    assert np.abs(sat[~ms] - base[~ms]).max() < 1e-3, "v43gsat changes Friday rows"
    ch = h[(p - base).abs() > 1e-3].groupby(["recording", "kind"]).size().to_dict()
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / "v47.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v43gsat.yaml", encoding="utf-8"))
    cfg.update(name="v47", built_by="scripts/build_v47.py",
               submit={"message": "v47: hidden = six TabPFN generations (Fri B/G shrunk .3, Sat D) + hidden-future = GBM "
                                  "alone (Fri .2 shrink, Sat D) on top of v36shr; both won as Friday probes (0.713, 0.714). "
                                  "FINAL-PICK CANDIDATE"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / "v47.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / "v47").mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", "configs/v47.yaml"], cwd=ROOT, capture_output=True)
    print(f"v47: rows changed vs v36shr {ch}; check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
