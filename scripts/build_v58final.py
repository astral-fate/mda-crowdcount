"""v58final: the aligned final pick = v56slot's SATURDAY rows (private board: six TabPFN generations + Rawdah slot phase
for camera D hidden, GBM-alone camera D hidden-future) + v57hf's FRIDAY rows (public 0.698: v54 + Friday hidden-future
post-prayer windows B x0.90 / G x1.25). Public score must read exactly v57hf (0.698); private = v56slot's.
Controls: differs from v57hf only on Saturday rows, from v56slot only on Friday rows.
  python scripts/build_v58final.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, FRI = ROOT / "submissions", "20260918_1100"
PUB, NAME = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("v57hf", "v58final")


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    fri = h.recording == FRI
    pub = pd.read_csv(SUB / f"{PUB}.csv").set_index("id").people.reindex(h.index)
    sat = pd.read_csv(SUB / "v56slot.csv").set_index("id").people.reindex(h.index)
    assert pub.notna().all() and sat.notna().all()
    p = sat.copy()
    p[fri] = pub[fri]
    assert (p - pub)[fri].abs().max() == 0 and (p - sat)[~fri].abs().max() == 0
    p.round(3).rename("people").reset_index().to_csv(SUB / f"{NAME}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v56slot.yaml", encoding="utf-8"))
    cfg.update(name=NAME, built_by="scripts/build_v58final.py",
               submit={"message": f"{NAME}: Friday = {PUB}, Saturday = v56slot (D six generations + Rawdah "
                                  "slot phase). FINAL PICK 1"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{NAME}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / NAME).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{NAME}.yaml"], cwd=ROOT, capture_output=True)
    for ref, tag in ((pub, PUB), (sat, "v56slot")):
        ch = h[(p - ref).abs() > 1e-3].groupby(["recording", "kind", "unit"]).size().to_dict()
        print(f"{NAME} vs {tag}: rows changed {ch}")
    print(f"check {'ok' if r.returncode == 0 else 'FAILED: ' + r.stdout.decode()[-400:] + r.stderr.decode()[-400:]}")


if __name__ == "__main__":
    main()
