"""Shrink-toward-reference candidates (one change each vs v27ms, FRIDAY rows only; Saturday stays v27ms).

The host's own reference (sample_submission) scores 1.0 by definition. Offline bank (2026-11-06): shrinking our
blend toward it hurts forecast and easy hidden cases but helps the HARD ones (hidden-future on B/G 0.640 -> 0.620 at
20%; replica day 09-11 hidden 0.871 -> 0.825 at 30%). Friday's hidden cameras B/G are a hard case (public ~0.73).
  v34hfshr : Friday hidden-future = 0.8 x v27ms + 0.2 x reference
  v34hshr  : Friday hidden        = 0.8 x v27ms + 0.2 x reference
  v34fcshr : Friday forecast      = 0.85 x v27ms + 0.15 x reference (offline says worse; real holes prefer the
             near-reference zero-shot models, so this is a public question)
Reading: kind score change = 4 x (public - 0.718).
  python scripts/build_v34shr.py -> submissions/v34*.csv, configs/v34*.yaml (checked)
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FRI = "20260918_1100"
CANDS = {  # name -> (kind, weight on reference)
    "v34hfshr": ("hidden-future", 0.2),
    "v34hshr": ("hidden", 0.2),
    "v34fcshr": ("forecast", 0.15),
}


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    read = lambda f: pd.read_csv(f).set_index("id").reindex(holes.index).people
    base = read(ROOT / "submissions" / "v27ms.csv")
    ref = read(ROOT / "data" / "raw" / "sample_submission.csv")
    assert base.notna().all() and ref.notna().all()
    for name, (kind, a) in CANDS.items():
        m = (holes.recording == FRI) & (holes.kind == kind)
        p = base.copy()
        p[m] = (1 - a) * base[m] + a * ref[m]
        out = p.round(3).rename("people").reset_index()
        (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
        out.to_csv(ROOT / "submissions" / f"{name}.csv", index=False)
        cfg = yaml.safe_load(open(ROOT / "configs" / "v27ms.yaml", encoding="utf-8"))
        cfg["name"] = name
        cfg["submit"] = {"message": f"{name}: v27ms with FRIDAY {kind} = {1-a:.2f} x v27ms + {a:.2f} x host reference "
                                    f"(shrink toward the reference; one-change public test, Saturday unchanged)"}
        yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
        subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        d = (p - base).abs() > 1e-3
        assert not d[~m].any()
        print(f"{name}: {int(m.sum())} Friday {kind} rows changed, mean |shift| {(p[m]-base[m]).abs().mean():.2f} people; checked")


if __name__ == "__main__":
    main()
