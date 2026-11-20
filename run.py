"""Single entry point for the MDA crowd-count pipeline.

  python run.py all     --config configs/v9.yaml      # gbm -> tabpfn -> chronos -> blend (+check); no submission
  python run.py gbm     --config configs/v8.yaml [--retrain | --infer]
  python run.py tabpfn  --config configs/v9.yaml      # TabPFN v2 + latest on Modal (HF_TOKEN / TABPFN_TOKEN in .env)
  python run.py chronos --config configs/v8.yaml      # uses cached Modal predictions, else re-runs Modal
  python run.py gapfill --config configs/v12.yaml     # Chronos-2 two-directional gap filling (missing holes)
  python run.py blend   --config configs/v8.yaml
  python run.py check   --config configs/v8.yaml
  python run.py submit  --config configs/v8.yaml      # uploads to Kaggle (uses .env)

Validation lives in src/cv2.py (8 folds; test-day folds are the honest proxy) and experiments/.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent / "src"))
import pipeline as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "gbm", "tabpfn", "chronos", "gapfill", "imputer", "blend", "check", "submit"])
    ap.add_argument("--config", default="configs/v8.yaml")
    ap.add_argument("--retrain", action="store_true", help="ignore saved models and retrain")
    ap.add_argument("--infer", action="store_true", help="load saved models only, never train")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if os.environ.get("MDA_RAW"):  # replica run: separate models/preds/submission names, never submitted
        cfg["name"] = f"{cfg['name']}@{os.environ.get('MDA_REP', 'rep')}"
        assert a.stage != "submit", "replica runs are never submitted"
    if cfg.get("built_by") and a.stage not in ("check", "submit"):
        sys.exit(f"{cfg['name']} is a post-hoc override built by {cfg['built_by']}; the generic pipeline would NOT "
                 f"reproduce it (audit 2026-11-07). Rebuild with that script instead.")
    if a.stage in ("all", "gbm"):
        P.stage_gbm(cfg, retrain=a.retrain, infer=a.infer)
    if a.stage in ("all", "tabpfn"):
        P.stage_tabpfn(cfg)
    if a.stage in ("all", "chronos"):
        P.stage_chronos(cfg)
    if a.stage in ("all", "gapfill"):
        P.stage_gapfill(cfg)
    if a.stage in ("all", "imputer"):
        P.stage_imputer(cfg)
    if a.stage in ("all", "blend"):
        P.stage_blend(cfg)
    if a.stage == "check":
        P.stage_check(cfg)
    if a.stage == "submit":
        P.stage_submit(cfg)


if __name__ == "__main__":
    main()
