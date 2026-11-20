"""v56slot: v54 with SATURDAY camera D hidden = six TabPFN generations (equal mean, as v43gsat / v54) WITH the Rawdah
20-minute slot phase added as inputs (G55: minute mod 20 + sin/cos; 8/8 camera D rehearsal cells better, mean -0.0097;
Saturday rehearsals about -0.015). Rawdah slots start at :00/:20/:40 (Nusuk schedule, user confirmed for September).
Context = the exact production payload (data/preds/v10/tabpfn_payload.pkl, key hidden|20260919_1100|cam_D), whose
feature 120 is 'tod' (hidden_feats: 12 visible cameras x 10 features, then tod, ...); the slot features are computed
from it. Control: the column must equal the hole minutes; v2 / auto refits without the slot features must reproduce
production. Friday is unchanged, so the public board will read exactly v54 (0.701).
  MDA_GPU=local python scripts/build_v56slot.py
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / p))
from common import ALL_CAMS  # noqa: E402
from features import hidden_feats  # noqa: E402
from build_v43gen import GENS, fit_predict  # noqa: E402

SUB, SAT, KEY, NAME = ROOT / "submissions", "20260919_1100", "hidden|20260919_1100|cam_D", "v56slot"


def with_slot(X, tod_col):
    ph = (X[:, tod_col] % 20).astype("float32")
    return np.hstack([X, ph[:, None], np.sin(2 * np.pi * ph / 20)[:, None], np.cos(2 * np.pi * ph / 20)[:, None]]).astype("float32")


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()]
    sel = holes[(holes.recording == SAT) & (holes.kind == "hidden") & (holes.unit == "cam_D")]
    ids = sel.id.values
    d = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))[KEY]
    feats = hidden_feats([c for c in ALL_CAMS if c != "cam_D"])
    tod_col = feats.index("tod")
    assert d["Xte"].shape[1] == len(feats) and tod_col == 120
    assert np.allclose(d["Xte"][:, tod_col], sel.minute_of_day.values), "tod column does not match the hole minutes"
    prod = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "tabpfn.csv").set_index("id").reindex(ids)
    base_auto = fit_predict("auto", d)
    e = np.abs(base_auto - prod.tabpfn_latest.values)
    print(f"control (no slot features): auto vs production mean |diff| {e.mean():.3f}")
    assert e.mean() < 0.2
    ds = dict(Xtr=with_slot(d["Xtr"], tod_col), ytr=d["ytr"], Xte=with_slot(d["Xte"], tod_col))
    G = pd.DataFrame({g: fit_predict(g, ds) for g in GENS}, index=ids)
    eq = G[GENS].mean(axis=1)
    G.assign(equal_all=eq).reset_index(names="id").to_csv(ROOT / "data" / "cache" / "v56_satD_slot_generations.csv", index=False)
    hidx = holes.set_index("id").index
    p = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(hidx)
    old = p[ids].copy()
    p[ids] = eq.values
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{NAME}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v54.yaml", encoding="utf-8"))
    cfg.update(name=NAME, built_by="scripts/build_v56slot.py",
               submit={"message": "v56slot: v54 with SATURDAY camera D hidden = six TabPFN generations + Rawdah 20-min slot "
                                  "phase inputs (G55, 8/8 rehearsal cells better). Friday identical to v54. FINAL-PICK CANDIDATE"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{NAME}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / NAME).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{NAME}.yaml"], cwd=ROOT, capture_output=True)
    base = pd.read_csv(SUB / "v54.csv").set_index("id").people.reindex(hidx)
    h = holes.set_index("id")
    ch = h[(p - base).abs() > 1e-3].groupby(["recording", "kind", "unit"]).size().to_dict()
    print(f"{NAME}: rows changed vs v54 {ch}; mean |shift| {np.abs(eq.values - old.values).mean():.2f} people (level {old.mean():.1f}); "
          f"check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
