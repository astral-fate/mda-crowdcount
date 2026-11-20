"""Overnight autopilot (authorised by the user on 2026-11-01 ~21:00 UTC):
 1. wait for the smoothed-label TabPFN run, score it, and decide per hole kind with a fixed rule
 2. write configs/v11.yaml (v10 + forecast bagging + smoothed labels where they won), build + check v11
 3. at 00:02 UTC submit v11, v10, v9 (fallback v10, v9, v8 if v11 fails) — 3 of 5 daily submissions
 4. collect public scores + leaderboard, write docs/overnight_report.md
Log: docs/overnight_log.txt
"""
import copy
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "docs" / "overnight_log.txt"
REPORT = ROOT / "docs" / "overnight_report.md"
CACHE = ROOT / "data" / "cache"
PY = sys.executable
ENV = dict(os.environ, OMP_NUM_THREADS="6", PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
for line in (ROOT / ".env").read_text().splitlines():
    k, _, v = line.partition("=")
    if k.strip():
        ENV.setdefault(k.strip(), v.strip())
COMP = ENV["KAGGLE_COMPETITION"]
notes = []


def log(msg):
    line = f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd, timeout=3 * 3600):
    log("$ " + " ".join(map(str, cmd)))
    p = subprocess.run(list(map(str, cmd)), cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="ignore")
    tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-25:])
    log(f"exit {p.returncode}\n{tail}")
    return p.returncode, p.stdout + p.stderr


def step1_decide():
    target = CACHE / "smooth_tab_v2.pkl"
    deadline = time.time() + 150 * 60
    while not target.exists() and time.time() < deadline:
        time.sleep(60)
    if not (target.exists() and (CACHE / "smooth_tab_latest.pkl").exists()):
        notes.append("Smoothed-label TabPFN results never arrived; all TabPFN smoothing left off.")
        return {}
    time.sleep(30)  # let the writer finish
    sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "src"))
    import exp_smooth_tab as E
    res = E.evaluate()
    dec = {}
    def better(g_all, g_real=None):
        if g_all not in res:
            return False
        ok = res[g_all]["smoothed"] < res[g_all]["raw"]
        if g_real and g_real in res:
            ok = ok and res[g_real]["smoothed"] <= 1.01 * res[g_real]["raw"]
        return ok
    rules = {"forecast": ("forecast (bag5 v2)", None), "hidden": ("hidden all", "hidden B/G/D"),
             "hidden_future": ("hidden-future all", "hidden-future B/G/D"), "missing": ("missing (tab avg)", None)}
    for kind, (ga, gr) in rules.items():
        if better(ga, gr):
            dec[kind] = 3
    lines = [f"| {g} | {v['raw']:.4f} | {v['smoothed']:.4f} |" for g, v in res.items()]
    notes.append("Smoothed-label TabPFN (test-day folds, lower is better):\n\n| group | raw labels | 3-min median labels |\n|---|---|---|\n"
                 + "\n".join(lines) + f"\n\nAdopted for TabPFN: {sorted(dec) or 'none'} "
                 "(rule: better on all cameras and not >1% worse on the real hidden cameras).")
    log(f"decision: tabpfn target_smooth = {dec}")
    return dec


def step2_build_v11(dec):
    cfg = yaml.safe_load(open(ROOT / "configs" / "v10.yaml", encoding="utf-8"))
    v11 = copy.deepcopy(cfg)
    v11["name"] = "v11"
    v11["gbm"]["forecast"]["target_smooth"] = 3          # GBM forecast: 0.644 -> 0.631 (both test days)
    v11["tabpfn"]["forecast_bags"] = 5                    # forecast blend 0.5515 -> 0.5487 (both test days)
    if dec:
        v11["tabpfn"]["target_smooth"] = dec
    v11["submit"]["message"] = ("v11: v10 + 5-bag TabPFN forecast + 3-min-median labels for GBM forecast"
                                + (f" and TabPFN {'/'.join(sorted(dec))}" if dec else ""))
    with open(ROOT / "configs" / "v11.yaml", "w", encoding="utf-8") as fh:
        fh.write("# v11 — written automatically by scripts/overnight.py from v10 + validated changes\n")
        yaml.safe_dump(v11, fh, sort_keys=False)
    mdir = ROOT / "models" / "v11"
    if mdir.exists():
        shutil.rmtree(mdir)
    shutil.copytree(ROOT / "models" / "v10", mdir)
    for f in mdir.glob("forecast_*"):                     # GBM forecast retrains on smoothed labels
        f.unlink()
    for f in ("submission.csv", "check.json"):
        (mdir / f).unlink(missing_ok=True)
    code, _ = run([PY, "run.py", "all", "--config", "configs/v11.yaml"])
    if code != 0 or not (ROOT / "submissions" / "v11.csv").exists():
        notes.append("v11 build FAILED — see docs/overnight_log.txt; submitted the fallback set instead.")
        return False
    # sanity: v11 must stay close to v10 (catches a silent bug before it reaches Kaggle)
    import numpy as np
    import pandas as pd
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    kind = te[te.id.notna()].set_index("id").kind
    a = pd.read_csv(ROOT / "submissions" / "v10.csv").set_index("id").people
    b = pd.read_csv(ROOT / "submissions" / "v11.csv").set_index("id").people
    rel = ((b - a).abs().groupby(kind).mean() / a.groupby(kind).mean()).round(3)
    log(f"v11 vs v10 relative mean change by kind: {rel.to_dict()}")
    notes.append(f"v11 vs v10, mean relative change per kind: {rel.to_dict()}")
    if (rel > 0.30).any() or not np.isfinite(b).all():
        notes.append("v11 changed more than 30% vs v10 on some kind — treated as broken, not submitted.")
        return False
    return True


def step3_submit(names):
    target = datetime(2026, 11, 2, 0, 2, tzinfo=timezone.utc)
    wait = (target - datetime.now(timezone.utc)).total_seconds()
    if wait > 0:
        log(f"waiting {wait / 60:.0f} min for the Kaggle daily quota reset (00:00 UTC)")
        time.sleep(wait)
    done = []
    for n in names:
        code, out = run([PY, "run.py", "submit", "--config", f"configs/{n}.yaml"], timeout=900)
        done.append((n, code == 0 and "Successfully submitted" in out))
        time.sleep(20)
    return done


def step4_report(done):
    out = ""
    for _ in range(30):  # up to ~30 min for scoring
        _, out = run([PY, "-m", "kaggle", "competitions", "submissions", COMP], timeout=300)
        if "PENDING" not in out:
            break
        time.sleep(60)
    _, lb = run([PY, "-m", "kaggle", "competitions", "leaderboard", COMP, "--show"], timeout=300)
    sub_lines = "\n".join(out.strip().splitlines()[:12])
    lb_lines = "\n".join(lb.strip().splitlines()[:14])
    REPORT.write_text(
        f"# Overnight report ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)\n\n"
        "Lower is better; 1.0 = host reference. Public board = one test recording (noisy); private = the other.\n\n"
        "## What ran\n\n" + "\n\n".join(f"- {n}" if not n.startswith("Smoothed") else n for n in notes) + "\n\n"
        "## Submissions made\n\n" + "\n".join(f"- {n}: {'submitted' if ok else 'FAILED'}" for n, ok in done) + "\n\n"
        "## Kaggle submissions (latest first)\n\n```\n" + sub_lines + "\n```\n\n"
        "## Leaderboard\n\n```\n" + lb_lines + "\n```\n\n"
        "## Next\n\n2 submissions left today. Pick the 2 final submissions by validation + public score "
        "(default: best of v11/v10 + the other). Full log: docs/overnight_log.txt\n", encoding="utf-8")
    log(f"report written: {REPORT}")


if __name__ == "__main__":
    log("overnight autopilot started")
    done = []
    try:
        dec = step1_decide()
        ok = step2_build_v11(dec)
        done = step3_submit(["v11", "v10", "v9"] if ok else ["v10", "v9", "v8"])
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        notes.append("An error occurred — see docs/overnight_log.txt.")
        if not done and datetime.now(timezone.utc) < datetime(2026, 11, 2, 23, 0, tzinfo=timezone.utc):
            try:
                done = step3_submit(["v10", "v9", "v8"])
            except Exception:
                log("ERROR in fallback submit\n" + traceback.format_exc())
    finally:
        try:
            step4_report(done)
        except Exception:
            log("ERROR writing report\n" + traceback.format_exc())
        log("overnight autopilot finished")
