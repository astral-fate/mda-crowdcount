"""v31sat = v30cf on Friday (unchanged) + two SATURDAY-only changes, for the final board (very likely Saturday = 48%).

  Saturday forecast        gbm .1 / fine-tuned Chronos .2 / TabPFN v2 .7 instead of the 4-model average (weights
                           chosen on the 4 Saturday tests: Sat fold + copies B, D, F; leave-one-test-out picks a
                           TabPFN-heavy set every time). Saturday mean 0.516 vs v10's recipe 0.545 vs the average
                           0.634. Columns from data/preds/v10 (fine-tuned Chronos = chronos.csv there; checked to
                           reproduce submissions/v10.csv exactly). The one contrary reading is Friday's public board.
  Saturday hidden-future   camera D: GBM alone instead of 1/3 GBM + 1/3 TabPFN v2 + 1/3 TabPFN latest. Offline on all
                           four D rehearsals: Fri-18 fold 0.528 vs 0.529, copy B 0.428 vs 0.576, C 0.612 vs 0.644,
                           F 0.597 vs 0.736.
On a Friday-only public board this scores exactly like v30cf; its value is only visible on the final board.
  python scripts/build_v31sat.py  -> submissions/v31sat.csv, configs/v31sat.yaml (checked)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SAT = "20260919_1100"


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    read = lambda f: pd.read_csv(f).set_index("id").reindex(holes.index)
    base = read(ROOT / "submissions" / "v30cf.csv").people
    gbm = read(ROOT / "data" / "preds" / "v27ms" / "gbm.csv").gbm
    ch_ft = read(ROOT / "data" / "preds" / "v10" / "chronos.csv").chronos
    tab = read(ROOT / "data" / "preds" / "v10" / "tabpfn.csv").tabpfn_v2
    sat = holes.recording == SAT
    p = base.copy()
    m_fc = sat & (holes.kind == "forecast")
    assert gbm[m_fc].notna().all() and ch_ft[m_fc].notna().all() and tab[m_fc].notna().all()
    p[m_fc] = (0.1 * gbm + 0.2 * ch_ft + 0.7 * tab)[m_fc]
    m_hf = sat & (holes.kind == "hidden-future")
    assert set(holes.loc[m_hf, "unit"]) == {"cam_D"}, "Saturday hidden-future is expected to be camera D only"
    assert gbm[m_hf].notna().all()
    p[m_hf] = gbm[m_hf].clip(lower=0)
    out = p.round(3).rename("people").reset_index()
    (ROOT / "models" / "v31sat").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "submissions" / "v31sat.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v30cf.yaml", encoding="utf-8"))
    cfg["name"] = "v31sat"
    cfg["submit"] = {"message": "v31sat: v30cf + Saturday only: forecast = gbm .1 / fine-tuned Chronos .2 / TabPFN v2 .7, camera D "
                                "hidden-future = GBM alone (weights chosen on 4 Saturday tests, 4 D rehearsals)"}
    yaml.safe_dump(cfg, open(ROOT / "configs" / "v31sat.yaml", "w", encoding="utf-8"), sort_keys=False)
    subprocess.run([sys.executable, "run.py", "check", "--config", "configs/v31sat.yaml"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    d = (p - base).abs() > 1e-3
    assert not d[~sat].any(), "a Friday row changed"
    print(f"v31sat written + checked: {int(d.sum())} Saturday rows differ from v30cf "
          f"(forecast {int(d[m_fc].sum())}, hidden-future {int(d[m_hf].sum())}); Friday identical")


if __name__ == "__main__":
    main()
