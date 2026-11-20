"""v33sat = v30cf on Friday (unchanged) + ONE Saturday-only change, for the final board (Saturday 19 Sep):
  Saturday hidden-future, camera D: GBM alone instead of 1/3 GBM + 1/3 TabPFN v2 + 1/3 TabPFN latest (offline on all
  four D rehearsals: Fri-18 fold 0.528 vs 0.529, copy B 0.428 vs 0.576, C 0.612 vs 0.644, F 0.597 vs 0.736).
It is v31sat WITHOUT the Saturday forecast change: v32tabfri (2026-11-05) showed that recipe scores 0.760 on real
Friday forecast holes against 0.716 for the v22fm mixture, so the Saturday forecast stays the v22fm mixture.
On a Friday-only public board this scores exactly like v30cf (0.719); its value is only visible on the final board.
  python scripts/build_v33sat.py  -> submissions/v33sat.csv, configs/v33sat.yaml (checked)
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SAT = "20260919_1100"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    read = lambda f: pd.read_csv(f).set_index("id").reindex(holes.index)
    base = read(ROOT / "submissions" / "v30cf.csv").people
    v31 = read(ROOT / "submissions" / "v31sat.csv").people
    gbm = read(ROOT / "data" / "preds" / "v27ms" / "gbm.csv").gbm
    sat = holes.recording == SAT
    m_hf = sat & (holes.kind == "hidden-future")
    assert set(holes.loc[m_hf, "unit"]) == {"cam_D"}, "Saturday hidden-future is expected to be camera D only"
    assert gbm[m_hf].notna().all()
    p = base.copy()
    p[m_hf] = gbm[m_hf].clip(lower=0)
    out = p.round(3).rename("people").reset_index()
    (ROOT / "models" / "v33sat").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "submissions" / "v33sat.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v30cf.yaml", encoding="utf-8"))
    cfg["name"] = "v33sat"
    cfg["submit"] = {"message": "v33sat: v30cf + Saturday only: camera D hidden-future = GBM alone (4 D rehearsals); "
                                "Saturday forecast kept = v22fm mixture after v32tabfri showed TabPFN-heavy loses on real holes"}
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"v33sat.yaml", "w", encoding="utf-8"), sort_keys=False)
    subprocess.run([sys.executable, "run.py", "check", "--config", "configs/v33sat.yaml"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    d = (p - base).abs() > 1e-3
    assert not d[~sat].any(), "a Friday row changed"
    assert not d[sat & (holes.kind != "hidden-future")].any(), "a Saturday non-hf row changed"
    same_as_v31 = ((p - v31).abs() <= 1e-3)[m_hf].all()
    print(f"v33sat written + checked: {int(d.sum())} Saturday hidden-future rows differ from v30cf; "
          f"Saturday hf identical to v31sat: {bool(same_as_v31)}; Friday and Saturday forecast identical to v30cf")


if __name__ == "__main__":
    main()
