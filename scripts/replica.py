"""Run a config end to end on replica tests and score it.
  python scripts/replica.py configs/replica/r11.yaml [--stage all|gbm|tabpfn|blend] [--retrain] [--tags A B C ...]
Copies run one after another (local GPU: one heavy job at a time). Each copy gets its own hidden cameras
(MDA_HIDDEN, scripts/replica_layouts.py) and, if the config's chronos paths contain {rep}, its own Chronos file.
Logs: data/replica/<tag>/<name>.log"""
import argparse, os, subprocess, sys
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from replica_layouts import BY_TAG  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--stage", default="all")
ap.add_argument("--retrain", action="store_true"); ap.add_argument("--tags", nargs="+", default=["A", "B"])
ap.add_argument("--no-score", action="store_true"); a = ap.parse_args()
name = yaml.safe_load(open(a.config, encoding="utf-8"))["name"]
bad = []
for tag in a.tags:
    L = BY_TAG[tag]
    env = dict(os.environ, MDA_RAW=str(ROOT / "data" / "replica" / tag / "raw"), MDA_REP=tag,
               MDA_HIDDEN=f"{L.source}={','.join(L.hidden)}",
               OMP_NUM_THREADS="4", PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    log = open(ROOT / "data" / "replica" / tag / f"{name}.log", "w", encoding="utf-8")
    # --stage may list several stages (e.g. chronos,blend); they run in order
    cmds = [" ".join([f'"{sys.executable}"', "run.py", st, "--config", f'"{a.config}"'] + (["--retrain"] if a.retrain else []))
            for st in a.stage.split(",")]
    print(f"[{tag}] running {a.stage}", flush=True)
    if subprocess.run(" && ".join(cmds), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, shell=True).returncode:
        bad.append(tag)
if bad:
    sys.exit(f"replica run failed for {bad}; see data/replica/<tag>/{name}.log")
if not a.no_score:
    import score_replica
    score_replica.main(name, cols=True)
