"""v40all: ONE candidate that stacks every fix with positive evidence, built declaratively and verified.

Each component below is declared once: the rows it may change, where its numbers come from, and its evidence row in
docs/ablation_log.md. The builder applies them in order on top of v27ms (the last fully pipeline-built file), checks
that each one changes ONLY its declared rows, and writes:
  submissions/v40all.csv, configs/v40all.yaml (built_by), models/manifests/v40all.json (hashes, rows per component),
  docs/candidates/v40all.md (human-readable component table).
Excluded on purpose (evidence negative or unvalidated): sample-submission leak (trap), camera D shrink (G23),
same-weekday D weighting (G28), donor gap fill for G (G34: tested only instead of pooled G, not on top of it).
  python scripts/build_v40all.py         -> exit 1 if a component touches undeclared rows or the check fails
  python -m pytest tests/test_v40all.py  -> pins the composition against the separately built candidates
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB, PRED = ROOT / "submissions", ROOT / "data" / "preds"
FRI, SAT = "20260918_1100", "20260919_1100"
NAME = "v40all"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def col(holes, path, c="people"):
    s = pd.read_csv(path).set_index("id")[c].reindex(holes.index)
    assert s.notna().all(), f"{path} misses rows"
    return s


# ---- components: each takes (holes, prediction Series edited in place, reference) and returns its declared mask ----
def c_fri_hidden_shrink(h, p, ref):
    m = (h.recording == FRI) & (h.kind == "hidden")
    p[m] = 0.7 * p[m] + 0.3 * ref[m]
    return m


def c_fri_hf_shrink(h, p, ref):
    m = (h.recording == FRI) & (h.kind == "hidden-future")
    p[m] = 0.8 * p[m] + 0.2 * ref[m]
    return m


def c_fri_g_pooled(h, p, ref):
    g = pd.read_csv(ROOT / "data" / "cache" / "v38gpool_friG.csv").set_index("id")
    m = pd.Series(h.index.isin(g.index), index=h.index)
    assert ((h[m].recording == FRI) & (h[m].kind == "hidden") & (h[m].unit == "cam_G")).all()
    p[g.index] = 0.7 * g.pooled + 0.3 * ref[g.index]  # pooled model, keeping the 0.3 Friday hidden shrink
    return m


def c_sat_d_hf_gbm(h, p, ref):
    m = (h.recording == SAT) & (h.kind == "hidden-future")
    p[m] = col(h, SUB / "v33sat.csv")[m]
    return m


def c_missing_partner(h, p, ref):
    m = h.kind == "missing"
    new, ctl = col(h, PRED / "v39pl" / "gbm.csv", "gbm"), col(h, PRED / "v39pl_ctl" / "gbm.csv", "gbm")
    assert np.allclose(ctl, col(h, PRED / "v27ms" / "gbm.csv", "gbm")), "control GBM no longer reproduces v27ms"
    p[m] = p[m] + 0.4 * (new[m] - ctl[m])  # the GBM carries weight .4 in the v27ms missing blend
    return m


COMPONENTS = [
    dict(name="Friday hidden shrink 0.3 toward host reference", fn=c_fri_hidden_shrink, evidence="chain v34hshr3",
         sources=["data/raw/sample_submission.csv"], public="-0.002 (measured)", days="Fri"),
    dict(name="Friday hidden-future shrink 0.2 toward host reference", fn=c_fri_hf_shrink, evidence="chain v34hfshr",
         sources=["data/raw/sample_submission.csv"], public="-0.001 (measured)", days="Fri"),
    dict(name="Friday hidden cam_G = pooled TabPFN (v2+latest, 3 seeds)", fn=c_fri_g_pooled, evidence="G24",
         sources=["data/cache/v38gpool_friG.csv"], public="-0.001 to -0.005 (rehearsals)", days="Fri"),
    dict(name="Saturday camera D hidden-future = GBM alone", fn=c_sat_d_hf_gbm, evidence="v31sat, G23",
         sources=["submissions/v33sat.csv"], public="invisible (Saturday only)", days="Sat"),
    dict(name="missing GBM + partner single-minute surprise", fn=c_missing_partner, evidence="G33",
         sources=["data/preds/v39pl/gbm.csv", "data/preds/v39pl_ctl/gbm.csv"], public="about -0.001 (offline)",
         days="both"),
]


def build():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    h = te[te.id.notna()].set_index("id")
    ref = col(h, ROOT / "data" / "raw" / "sample_submission.csv")
    p = col(h, SUB / "v27ms.csv").copy()
    log = []
    for c in COMPONENTS:
        before = p.copy()
        m = c["fn"](h, p, ref)
        changed = (p - before).abs() > 1e-9
        by = h[changed].groupby(["recording", "kind"]).size()
        log.append(dict(component=c["name"], evidence=c["evidence"], days=c["days"], public=c["public"],
                        rows_declared=int(m.sum()), rows_changed=int(changed.sum()),
                        stray_rows=int((changed & ~m).sum()),
                        mean_abs_shift=round(float((p - before)[changed].abs().mean()) if changed.any() else 0.0, 3),
                        by_day_kind={f"{a[-4:]}/{b}": int(v) for (a, b), v in by.items()},
                        sources={s: sha(ROOT / s) for s in c["sources"]}))
    return h, p, log


def main():
    h, p, log = build()
    for c in log:
        print(f"{'OK ' if not c['stray_rows'] else 'BAD'} {c['component']:58s} changed {c['rows_changed']:4d} rows, "
              f"stray {c['stray_rows']}, mean shift {c['mean_abs_shift']}")
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{NAME}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v37sat.yaml", encoding="utf-8"))
    cfg.update(name=NAME, built_by="scripts/build_v40all.py",
               submit={"message": "v40all: v27ms + Fri hidden/hf shrinks + Fri hidden G pooled TabPFN + Sat D hf GBM "
                                  "+ missing partner-minute GBM (components: docs/candidates/v40all.md)"})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{NAME}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / NAME).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{NAME}.yaml"], cwd=ROOT,
                       capture_output=True, text=True)
    man = dict(name=NAME, base="submissions/v27ms.csv", base_sha=sha(SUB / "v27ms.csv"),
               output_sha=sha(SUB / f"{NAME}.csv"), check_ok=r.returncode == 0, components=log)
    (ROOT / "models" / "manifests").mkdir(parents=True, exist_ok=True)
    json.dump(man, open(ROOT / "models" / "manifests" / f"{NAME}.json", "w"), indent=1)
    md = ["# v40all: every fix with positive evidence, in one file", "",
          f"Built by `scripts/build_v40all.py` on top of `submissions/v27ms.csv` (sha {man['base_sha']}). "
          f"Output sha {man['output_sha']}. Pipeline check: {'passed' if man['check_ok'] else 'FAILED'}.", "",
          "| # | Component | Days | Rows changed | Mean shift (people) | Evidence | Expected public effect |",
          "|---|---|---|---|---|---|---|"]
    for i, c in enumerate(log, 1):
        md.append(f"| {i} | {c['component']} | {c['days']} | {c['rows_changed']} | {c['mean_abs_shift']} | "
                  f"{c['evidence']} | {c['public']} |")
    md += ["", "Excluded on purpose: the sample-submission leak (scored 0.804, a trap); the camera D shrink (G23, hurt 3 "
           "of 4 D rehearsals); same-weekday D weighting (G28, within seed noise, hurt Fridays); donor gap fill for G "
           "(G34, only tested instead of pooled G, not on top of it).", "",
           "Reading the public score: only Friday rows are scored there, so components 1-3 and the Friday half of 5 "
           "are visible; component 4 and the Saturday half of 5 count only on the private board.", "",
           "Rebuild and verify: `python scripts/build_v40all.py` (exit 1 if a component touches undeclared rows or the "
           "check fails) and `python -m pytest tests/test_v40all.py`."]
    (ROOT / "docs" / "candidates").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "candidates" / f"{NAME}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote submissions/{NAME}.csv (sha {man['output_sha']}), check {'ok' if man['check_ok'] else 'FAILED'}")
    sys.exit(1 if any(c["stray_rows"] for c in log) or not man["check_ok"] else 0)


if __name__ == "__main__":
    main()
