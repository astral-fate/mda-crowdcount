"""v43gsat / v43g36: SATURDAY camera D hidden = EQUAL mean of all six TabPFN generations (G41).

Evidence (experiments/exp_tabpfn_generations.py, pre-registered candidate 'equal_all', bar > 0.01 and most cells):
  camera D rehearsals  prod (v2 + v3.5) 0.604 -> equal_all 0.583, better on 3 of 4 (B, C, F; Fri18 fold 0.497 -> 0.505)
  cameras B/G          0.749 -> 0.744 (6 of 8 cells, misses the bar; Friday camera B worse) -> Friday is NOT changed.
Context = the exact production payload (data/preds/v10/tabpfn_payload.pkl, key hidden|20260919_1100|cam_D: 2085
training rows from other days, 285 Saturday camera D hidden holes). Control: v2 and 'auto' (= v3.5) refits must
reproduce the production columns tabpfn_v2 / tabpfn_latest of data/preds/v27ms/tabpfn.csv.
Outputs: data/cache/v43_satD_generations.csv (per-hole prediction of every generation), and
  v43gsat = v37sat with Saturday hidden D replaced   (final-pick candidate; v37sat also has D hf = GBM alone)
  v43g36  = v36shr with Saturday hidden D replaced   (hedge: keeps the 3-model D hidden-future average)
Neither changes a Friday row, so the public board cannot score them (it will read exactly 0.715).
  MDA_GPU=local python scripts/build_v43gen.py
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
SUB = ROOT / "submissions"
KEY, SAT = "hidden|20260919_1100|cam_D", "20260919_1100"
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


def fit_predict(gen, d):
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    if gen == "auto":
        m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=0)
    else:
        m = TabPFNRegressor.create_default_for_version(ModelVersion(gen), device="cuda", ignore_pretraining_limits=True,
                                                       random_state=0)
    m.fit(d["Xtr"], d["ytr"])
    p = np.clip(np.expm1(np.asarray(m.predict(d["Xte"], output_type="median"))), 0, None)
    del m
    torch.cuda.empty_cache()
    return p


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()]
    H = holes[holes.recording == SAT]
    ids = H[(H.kind == "hidden") & (H.unit == "cam_D")].id.values
    d = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))[KEY]
    assert len(ids) == len(d["Xte"])
    G = pd.DataFrame({g: fit_predict(g, d) for g in GENS}, index=ids)
    prod = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "tabpfn.csv").set_index("id").reindex(ids)
    e2, el = (G.v2 - prod.tabpfn_v2).abs(), (G.auto - prod.tabpfn_latest).abs()
    print(f"control: refit v2 vs production mean |diff| {e2.mean():.3f} max {e2.max():.3f}; auto vs production latest "
          f"mean {el.mean():.3f} max {el.max():.3f} (mean level {prod.tabpfn_v2.mean():.1f})")
    # GPU / package-version jitter is allowed (v2 refit max 0.7 people on level ~29); a wrong context is not
    assert e2.mean() < 0.2 and el.mean() < 0.2 and e2.max() < 1.5 and el.max() < 1.5, \
        "refit does not reproduce production; context or version mapping differs"
    G["equal_all"] = G[GENS].mean(axis=1)
    G.reset_index(names="id").to_csv(ROOT / "data" / "cache" / "v43_satD_generations.csv", index=False)
    hidx = holes.set_index("id").index
    for name, parent in (("v43gsat", "v37sat"), ("v43g36", "v36shr")):
        p = pd.read_csv(SUB / f"{parent}.csv").set_index("id").people.reindex(hidx)
        old = p[ids].copy()
        assert np.allclose(old, (0.5 * prod.tabpfn_v2 + 0.5 * prod.tabpfn_latest).round(3), atol=2e-3), \
            f"{parent} Saturday hidden D is not the production v2/latest average"
        p[ids] = G.equal_all.values
        p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
        cfg = yaml.safe_load(open(ROOT / "configs" / f"{parent}.yaml", encoding="utf-8"))
        cfg.update(name=name, built_by="scripts/build_v43gen.py",
                   submit={"message": f"{name}: {parent} with SATURDAY camera D hidden = equal mean of six TabPFN "
                                      f"generations (v2, v2.5, v2.6, v3, v3.5, auto; G41). Friday unchanged."})
        yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
        (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT,
                           capture_output=True, text=True)
        print(f"{name}: {len(ids)} Saturday hidden D rows changed, mean |shift| {np.abs(G.equal_all.values - old.values).mean():.2f} "
              f"people (level {old.mean():.1f}), check {'ok' if r.returncode == 0 else 'FAILED'}")
    print("per-generation mean on the 285 holes:", G[GENS].mean().round(1).to_dict())


if __name__ == "__main__":
    main()
