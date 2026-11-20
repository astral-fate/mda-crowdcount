"""v45g6: v36shr with FRIDAY hidden camera G = equal mean of six TabPFN generations, Friday 0.3 shrink kept.

Evidence (experiments/exp_tabpfn_generations.py BG, pre-registered equal_all): camera G better on 4/4 rehearsals
(A 0.950->0.936, E 0.770->0.750, D 0.688->0.683, Sat19 0.741->0.730; mean -0.0125, passes the 0.01 bar for G).
Camera B got worse (Friday rehearsals A, E), so B is NOT changed. Context = exact production payload
(data/preds/v10/tabpfn_payload.pkl, key hidden|20260918_1100|cam_G) with the same control as build_v43gen.
  MDA_GPU=local python scripts/build_v45g6.py
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v43gen import GENS, fit_predict  # noqa: E402

SUB, FRI, KEY, NAME = ROOT / "submissions", "20260918_1100", "hidden|20260918_1100|cam_G", "v45g6"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()]
    ids = holes[(holes.recording == FRI) & (holes.kind == "hidden") & (holes.unit == "cam_G")].id.values
    d = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))[KEY]
    assert len(ids) == len(d["Xte"])
    G = pd.DataFrame({g: fit_predict(g, d) for g in GENS}, index=ids)
    prod = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "tabpfn.csv").set_index("id").reindex(ids)
    e2, el = (G.v2 - prod.tabpfn_v2).abs(), (G.auto - prod.tabpfn_latest).abs()
    print(f"control: v2 mean |diff| {e2.mean():.3f} max {e2.max():.3f}; auto mean {el.mean():.3f} max {el.max():.3f} "
          f"(level {prod.tabpfn_v2.mean():.1f})")
    assert e2.mean() < 0.2 and el.mean() < 0.2 and e2.max() < 1.5 and el.max() < 1.5
    eq = G[GENS].mean(axis=1)
    G.assign(equal_all=eq).reset_index(names="id").to_csv(ROOT / "data" / "cache" / "v45_friG_generations.csv", index=False)
    ref = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv").set_index("id").people.reindex(ids)
    p = pd.read_csv(SUB / "v36shr.csv").set_index("id").people.reindex(holes.id.values)
    old = p[ids].copy()
    assert np.allclose(old, (0.7 * (0.5 * prod.tabpfn_v2 + 0.5 * prod.tabpfn_latest) + 0.3 * ref).round(3), atol=2e-3)
    p[ids] = 0.7 * eq.values + 0.3 * ref.values
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{NAME}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v36shr.yaml", encoding="utf-8"))
    cfg.update(name=NAME, built_by="scripts/build_v45g6.py",
               submit={"message": "v45g6: v36shr with FRIDAY hidden cam_G = 0.7 x equal mean of six TabPFN generations "
                                  "+ 0.3 x host reference (G41: G better on 4/4 rehearsals). Camera B and Saturday unchanged"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{NAME}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / NAME).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{NAME}.yaml"], cwd=ROOT, capture_output=True)
    print(f"{NAME}: {len(ids)} Friday hidden G rows changed, mean |shift| {np.abs(p[ids].values - old.values).mean():.2f} "
          f"people (level {old.mean():.1f}), check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
