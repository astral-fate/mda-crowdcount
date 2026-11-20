"""v50mega: hidden cameras from a MEGA TabPFN ensemble = 6 generations x 4 seeds x 16 internal estimators (vs the
1 seed x 8 estimators of dp_hid6 / v43gsat). Scale-up of the one model family that won on real holes (dp_hid6 0.713).
Keys (exact production payload data/preds/v10/tabpfn_payload.pkl): Friday hidden cam_B, cam_G; Saturday hidden cam_D.
  Friday rows  = 0.7 x mega mean + 0.3 ref (v36shr shrink kept);  Saturday camera D = mega mean (as v43gsat, no shrink)
  v50mega = v47 with those 849 hidden rows replaced.  Public test: compare with v47 (same rows otherwise).
Per-member predictions saved to data/cache/v50_mega_members.csv.
  MDA_GPU=local python scripts/build_v50mega.py
"""
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5"]   # 'auto' == v3.5 (identical predictions, G41); it gets double weight below
SEEDS, NEST = (0, 1, 2, 3), 16
SUB = ROOT / "submissions"
KEYS = {"hidden|20260918_1100|cam_B": 0.3, "hidden|20260918_1100|cam_G": 0.3, "hidden|20260919_1100|cam_D": 0.0}


def fit(gen, seed, d):
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    m = TabPFNRegressor.create_default_for_version(ModelVersion(gen), device="cuda", ignore_pretraining_limits=True,
                                                   random_state=seed, n_estimators=NEST)
    m.fit(d["Xtr"], d["ytr"])
    p = np.clip(np.expm1(np.asarray(m.predict(d["Xte"], output_type="median"))), 0, None)
    del m
    torch.cuda.empty_cache()
    return p


def members_for(key):
    """fit every (generation, seed) member for one camera key; saved after each generation, resumable."""
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()]
    _, rec, cam = key.split("|")
    ids = holes[(holes.recording == rec) & (holes.kind == "hidden") & (holes.unit == cam)].id.values
    out = ROOT / "data" / "cache" / f"v50_mega_{rec}_{cam}.csv"
    M = pd.read_csv(out, index_col=0) if out.exists() else pd.DataFrame(index=ids)
    d = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))[key]
    t0 = time.time()
    for g in GENS:
        cols = [f"{g}|s{s}" for s in SEEDS]
        if all(c in M.columns for c in cols):
            continue
        for c, s in zip(cols, SEEDS):
            M[c] = fit(g, s, d)
        M.to_csv(out)
        print(f"  {key} {g} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"  {key}: all {M.shape[1]} members saved; seed spread {M.std(axis=1).mean():.3f}", flush=True)


def compose():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()]
    hidx = holes.set_index("id")
    ref = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv").set_index("id").people.reindex(hidx.index)
    p = pd.read_csv(SUB / "v47.csv").set_index("id").people.reindex(hidx.index)
    base = p.copy()
    for key, shrink in KEYS.items():
        _, rec, cam = key.split("|")
        M = pd.read_csv(ROOT / "data" / "cache" / f"v50_mega_{rec}_{cam}.csv", index_col=0)
        assert M.shape[1] == len(GENS) * len(SEEDS), f"{key} incomplete"
        gen_means = pd.DataFrame({g: M[[c for c in M if c.startswith(g + "|")]].mean(axis=1) for g in GENS})
        mega = (gen_means.sum(axis=1) + gen_means["v3.5"]) / (len(GENS) + 1)   # v3.5 double, matching equal_all
        p[M.index] = (1 - shrink) * mega.values + shrink * ref[M.index].values
        print(f"  {key}: {len(M)} rows, mean |shift vs v47| {np.abs(p[M.index] - base[M.index]).mean():.3f} people "
              f"(level {base[M.index].mean():.1f})")
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / "v50mega.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v47.yaml", encoding="utf-8"))
    cfg.update(name="v50mega", built_by="scripts/build_v50mega.py",
               submit={"message": "v50mega: v47 with hidden (Fri B/G, Sat D) = mega TabPFN ensemble, 6 generations x 4 "
                                  "seeds x 16 estimators (scale-up of dp_hid6)"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / "v50mega.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / "v50mega").mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", "configs/v50mega.yaml"], cwd=ROOT, capture_output=True)
    ch = hidx[(p - base).abs() > 1e-3].groupby(["recording", "kind"]).size().to_dict()
    print(f"v50mega: rows changed vs v47 {ch}; check {'ok' if r.returncode == 0 else 'FAILED'}")


def main():
    """python scripts/build_v50mega.py <key index 0|1|2>  -> members of one camera (own process, low memory)
       python scripts/build_v50mega.py compose          -> v50mega.csv from the three saved member files"""
    arg = sys.argv[1] if len(sys.argv) > 1 else "compose"
    if arg == "compose":
        compose()
    else:
        members_for(list(KEYS)[int(arg)])


if __name__ == "__main__":
    main()
