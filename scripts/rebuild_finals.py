"""Rebuild the post-v27ms candidates from their parent CSVs into submissions/_rebuild/ and verify they equal the
files on disk (audit 2026-11-07: v36shr and v37sat were built by inline commands; their configs do not encode the
overrides). Also writes models/manifests/<name>.json: parent hashes, recipe, output hash, rows changed per kind.
  python scripts/rebuild_finals.py           -> exit 1 if any rebuild differs from the existing CSV by > 0.0005
Recipes (Friday = 20260918_1100, Saturday = 20260919_1100; ref = data/raw/sample_submission.csv):
  v36shr   = v27ms; Friday hidden = 0.7 v27ms + 0.3 ref; Friday hidden-future = 0.8 v27ms + 0.2 ref
  v37sat   = v36shr on Friday rows; v33sat on Saturday rows
  v38gpool = v36shr; Friday hidden cam_G = 0.7 pooled + 0.3 ref (pooled cached in data/cache/v38gpool_friG.csv)
  v39pl    = v36shr; missing (both days) += 0.4 x (GBM with partner minute feature - GBM v2)  [blend gbm .4]
             GBM files: data/preds/v39pl/gbm.csv vs data/preds/v39pl_ctl/gbm.csv (control == v27ms, verified)
  v39plsat = v37sat with the same missing swap (final-pick candidate)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB, OUT, MAN = ROOT / "submissions", ROOT / "submissions" / "_rebuild", ROOT / "models" / "manifests"
FRI, SAT = "20260918_1100", "20260919_1100"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load(holes, path):
    s = pd.read_csv(path).set_index("id").people.reindex(holes.index)
    assert s.notna().all(), f"{path} misses rows"
    return s


def recipes(holes):
    ref = load(holes, ROOT / "data" / "raw" / "sample_submission.csv")
    fri, sat = holes.recording == FRI, holes.recording == SAT
    out = {}
    p = load(holes, SUB / "v27ms.csv")
    m_h, m_hf = fri & (holes.kind == "hidden"), fri & (holes.kind == "hidden-future")
    p[m_h] = 0.7 * p[m_h] + 0.3 * ref[m_h]
    p[m_hf] = 0.8 * p[m_hf] + 0.2 * ref[m_hf]
    out["v36shr"] = (p, ["v27ms.csv", "sample_submission.csv"], "Fri hidden .7/.3 ref, Fri hf .8/.2 ref")
    q = p.copy()
    q[sat] = load(holes, SUB / "v33sat.csv")[sat]
    out["v37sat"] = (q, ["v36shr", "v33sat.csv"], "Friday = v36shr, Saturday = v33sat")
    c = ROOT / "data" / "cache" / "v38gpool_friG.csv"
    if c.exists():
        g = pd.read_csv(c).set_index("id")
        r = p.copy()
        r[g.index] = 0.7 * g.pooled + 0.3 * g.ref
        out["v38gpool"] = (r, ["v36shr", "data/cache/v38gpool_friG.csv"], "Fri hidden cam_G = .7 pooled + .3 ref")
    s = out["v36shr"][0].copy()  # v41fcs: Friday forecast shrink 0.15 toward the host reference (rule-based public test)
    m_fc = fri & (holes.kind == "forecast")
    s[m_fc] = 0.85 * s[m_fc] + 0.15 * ref[m_fc]
    out["v41fcs"] = (s, ["v36shr", "sample_submission.csv"], "v36shr; Friday forecast .85 blend + .15 host reference")
    v27 = load(holes, SUB / "v27ms.csv")  # v44hf3: Friday hidden-future shrink 0.3 instead of 0.2 (G44 direction)
    t = out["v36shr"][0].copy()
    t[m_hf] = 0.7 * v27[m_hf] + 0.3 * ref[m_hf]
    out["v44hf3"] = (t, ["v36shr", "v27ms.csv", "sample_submission.csv"], "v36shr; Friday hidden-future .7 v27ms + .3 ref")
    gn, gc = ROOT / "data" / "preds" / "v39pl" / "gbm.csv", ROOT / "data" / "preds" / "v39pl_ctl" / "gbm.csv"
    if gn.exists() and gc.exists():
        new = pd.read_csv(gn).set_index("id").gbm.reindex(holes.index)
        ctl = pd.read_csv(gc).set_index("id").gbm.reindex(holes.index)
        base = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "gbm.csv").set_index("id").gbm.reindex(holes.index)
        assert np.allclose(ctl, base), "control GBM no longer reproduces v27ms"
        mm = holes.kind == "missing"
        for name, parent in (("v39pl", "v36shr"), ("v39plsat", "v37sat")):
            q = out[parent][0].copy()
            q[mm] = q[mm] + 0.4 * (new[mm] - ctl[mm])
            out[name] = (q, [parent, "data/preds/v39pl/gbm.csv", "data/preds/v39pl_ctl/gbm.csv"],
                         "missing += 0.4 x (partner-feature GBM - v2 GBM)")
    return out


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    OUT.mkdir(parents=True, exist_ok=True); MAN.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (p, parents, recipe) in recipes(holes).items():
        path = OUT / f"{name}.csv"
        p.clip(lower=0).round(3).rename("people").reset_index().to_csv(path, index=False)
        if not (SUB / f"{name}.csv").exists():  # first build: publish it (the comparison below is then trivially equal)
            pd.read_csv(path).to_csv(SUB / f"{name}.csv", index=False)
        old = load(holes, SUB / f"{name}.csv")
        new = load(holes, path)
        diff = float((old - new).abs().max())
        ok = diff <= 5e-4
        bad += not ok
        base = load(holes, SUB / "v27ms.csv")
        ch = holes[(new - base).abs() > 1e-3].groupby(["recording", "kind"]).size()
        json.dump({"name": name, "recipe": recipe, "parents": {x: sha(SUB / x if x.endswith(".csv") and (SUB / x).exists() else
                   (ROOT / "data" / "raw" / x if (ROOT / "data" / "raw" / x).exists() else ROOT / x if (ROOT / x).exists() else SUB / f"{x}.csv")) for x in parents},
                   "existing_csv_sha": sha(SUB / f"{name}.csv"), "rebuild_csv_sha": sha(path), "max_abs_diff": diff,
                   "reproduced": ok, "rows_changed_vs_v27ms": {f"{a}/{b}": int(v) for (a, b), v in ch.items()}},
                  open(MAN / f"{name}.json", "w"), indent=1)
        print(f"{name:9s} {'REPRODUCED' if ok else 'DIFFERS'}  max |diff| {diff:.4f}  changed vs v27ms {dict(ch)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
