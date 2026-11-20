"""Decision probes for the FINAL pick (2026-11-07). The public board only scores Friday, so each file applies, on
FRIDAY, the method that a Saturday-only final candidate relies on. Its public score is real-hole evidence for that
method. Reading: one-kind change = 4 x (public - 0.715), against v36shr (0.715).

  dp_hid6    Friday hidden B AND G = 0.7 x equal mean of six TabPFN generations + 0.3 ref (v36shr shrink kept)
             -> tests the method behind v43gsat's Saturday camera D hidden (G41).
             <= 0.715: keep it in the final;  >= 0.717: drop it (final pick 1 becomes v37sat).
  dp_hfgbm   Friday hidden-future B/G = 0.8 x GBM alone + 0.2 ref (v36shr: 0.8 x 3-model average + 0.2 ref)
             -> tests v37sat / v43gsat's Saturday camera D hidden-future = GBM alone (v31sat, G23).
             <= 0.715: keep GBM alone;  >= 0.717: use the 3-model average (final pick 1 becomes v43g36).
Both are built from the exact production inputs (TabPFN payload of data/preds/v10, GBM of data/preds/v27ms).
They are measurements: never select dp_* as a final submission.
  MDA_GPU=local python scripts/build_decision_probes.py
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

SUB, FRI = ROOT / "submissions", "20260918_1100"


def write(name, p, message):
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v36shr.yaml", encoding="utf-8"))
    cfg.update(name=name, built_by="scripts/build_decision_probes.py", submit={"message": message})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
    assert r.returncode == 0, f"{name} check failed"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v36shr.csv").set_index("id").people.reindex(holes.index)
    ref = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv").set_index("id").people.reindex(holes.index)
    prod = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "tabpfn.csv").set_index("id")
    payload = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))

    # dp_hid6: Friday hidden B and G
    p = base.copy()
    for cam in ("cam_B", "cam_G"):
        ids = holes[(holes.recording == FRI) & (holes.kind == "hidden") & (holes.unit == cam)].index
        d = payload[f"hidden|{FRI}|{cam}"]
        G = pd.DataFrame({g: fit_predict(g, d) for g in GENS}, index=ids)
        e = (G.auto - prod.tabpfn_latest.reindex(ids)).abs()
        print(f"  {cam}: control auto vs production mean |diff| {e.mean():.3f}")
        assert e.mean() < 0.2
        p[ids] = 0.7 * G[GENS].mean(axis=1) + 0.3 * ref[ids]
        print(f"  {cam}: {len(ids)} rows, mean |shift| {np.abs(p[ids] - base[ids]).mean():.2f} people")
    write("dp_hid6", p, "DECISION PROBE (never a final): Friday hidden B+G = 0.7 x equal mean of six TabPFN generations "
                        "+ 0.3 ref; tests the method behind v43gsat's Saturday camera D hidden")

    # dp_hfgbm: Friday hidden-future = GBM alone
    gbm = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "gbm.csv").set_index("id").gbm.reindex(holes.index)
    m = (holes.recording == FRI) & (holes.kind == "hidden-future")
    q = base.copy()
    q[m] = 0.8 * gbm[m] + 0.2 * ref[m]
    print(f"  hf: {int(m.sum())} rows, mean |shift| {np.abs(q[m] - base[m]).mean():.2f} people")
    write("dp_hfgbm", q, "DECISION PROBE (never a final): Friday hidden-future = 0.8 x GBM alone + 0.2 ref; tests "
                         "v43gsat's Saturday camera D hidden-future = GBM alone")
    for n in ("dp_hid6", "dp_hfgbm"):
        x = pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(holes.index)
        ch = holes[(x - base).abs() > 1e-3].groupby(["recording", "kind"]).size().to_dict()
        print(f"{n}: rows changed vs v36shr {ch}")


if __name__ == "__main__":
    main()
