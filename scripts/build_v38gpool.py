"""v38gpool: v36shr with FRIDAY hidden camera G = blend of v36shr and the POOLED TabPFN hidden model (G24 follow-up).

Pooled model (experiments/exp_pooled_hidden.py, variant "pool"): one TabPFN context of 10k random rows from every
(recording, target camera) pair on a fixed feature template, INCLUDING the Friday test day's own visible cameras as
labelled rows (allowed: hidden holes may use the whole released table). Offline it hurt camera B everywhere and helped
camera G on both Friday rehearsals (A 1.003 -> 0.903, E 0.836 -> 0.705), so only Friday hidden G rows change.
Hidden-future rows are NOT touched (they may not use rows after their now). Saturday is unchanged.
  python scripts/build_v38gpool.py --w 1.0 --ver both --seeds 3  -> submissions/v38gpool.csv, configs/v38gpool.yaml (checked)
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import train as T  # noqa: E402
from common import ALL_CAMS, plaza_profile  # noqa: E402
from exp_d_specialist import tables, tabpfn_version  # noqa: E402
from exp_pooled_hidden import TEMPLATE, contexts, pooled_rows  # noqa: E402

FRI = "20260918_1100"
TGT = "cam_G"


def pooled_predictions(ver, seeds):
    from tabpfn.constants import ModelVersion
    vers = [ModelVersion.V2, None] if ver == "both" else [ModelVersion.V2 if ver == "v2" else None]
    W_tr, W_te, rec = tables(ROOT / "data" / "raw", FRI)
    assert TGT not in W_te.columns and "cam_B" not in W_te.columns
    vis = [c for c in ALL_CAMS if c in W_te.columns]
    prof = plaza_profile({r: W_tr[r] for r in W_tr})
    wd = T.weekday_of(rec, FRI)
    parts = []
    for r, W in W_tr.items():
        for X in [c for c in ALL_CAMS if c in W.columns]:
            parts.append(pooled_rows(W, X, prof, T.weekday_of(rec, r), True).assign(rec=r, src="other"))
    for X in vis:
        parts.append(pooled_rows(W_te, X, prof, wd, True).assign(rec=FRI, src="testday"))
    pool = pd.concat(parts, ignore_index=True)
    pool = pool[pool.y.notna()]
    q = pooled_rows(W_te, TGT, prof, wd, False)
    feats = TEMPLATE + ["tgt_id"] + [f"is_{c}" for c in ALL_CAMS]
    print(f"pool rows {len(pool)} ({int((pool.src == 'testday').sum())} from the test day); query minutes {len(q)}")
    preds = []
    for V in vers:
        for s in range(seeds):
            ctx = pool.iloc[contexts(pool, TGT, seed=s)["pool"]]
            lp = tabpfn_version(ctx[feats].values.astype("float32"), np.log1p(ctx.y.values).astype("float32"),
                                q[feats].values.astype("float32"), V, seed=s)
            preds.append(np.clip(np.expm1(lp), 0, None))
            print(f"  {'v2' if V is not None else 'latest'} seed {s} done", flush=True)
    return pd.Series(np.mean(preds, axis=0), index=q.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=1.0, help="weight on the pooled model (1 - w on v36shr)")
    ap.add_argument("--ver", default="both", help="v2 | latest | both (average, like production)")
    ap.add_argument("--shrink", type=float, default=0.3, help="v36shr's weight on the host reference for Friday hidden")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--name", default="v38gpool")
    a = ap.parse_args()
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    base = pd.read_csv(ROOT / "submissions" / "v36shr.csv").set_index("id").reindex(holes.index).people
    ref = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv").set_index("id").reindex(holes.index).people
    assert base.notna().all() and ref.notna().all()
    m = (holes.recording == FRI) & (holes.kind == "hidden") & (holes.unit == TGT)
    pooled = pooled_predictions(a.ver, a.seeds)
    pg = pooled.reindex(holes.loc[m, "minute_of_day"].values)
    assert pg.notna().all(), "pooled prediction missing for some Friday hidden G minutes"
    # v36shr Friday hidden = (1 - shrink) x model + shrink x ref; swap the model part, keep the shrink
    model = (base[m].values - a.shrink * ref[m].values) / (1 - a.shrink)
    pd.DataFrame({"id": holes.index[m], "v36shr": base[m].values, "model": model, "pooled": pg.values,
                  "ref": ref[m].values}).to_csv(ROOT / "data" / "cache" / f"{a.name}_friG.csv", index=False)
    p = base.copy()
    p[m] = (1 - a.shrink) * ((1 - a.w) * model + a.w * pg.values) + a.shrink * ref[m].values
    out = p.round(3).rename("people").reset_index()
    (ROOT / "models" / a.name).mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "submissions" / f"{a.name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v36shr.yaml", encoding="utf-8"))
    cfg["name"] = a.name
    cfg["submit"] = {"message": f"{a.name}: v36shr with FRIDAY hidden cam_G model = {1-a.w:.2f} x production + {a.w:.2f} x pooled "
                                f"TabPFN ({a.ver}) hidden model (one context over all camera pairs incl. the test day's "
                                f"visible cameras; {a.seeds} seeds), still shrunk {a.shrink:.1f} toward the reference. "
                                f"Hidden-future and Saturday unchanged."}
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{a.name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{a.name}.yaml"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    d = (p - base).abs() > 1e-3
    assert not d[~m].any()
    print(f"{a.name}: {int(m.sum())} Friday hidden {TGT} rows changed, mean |shift| {(p[m]-base[m]).abs().mean():.2f} "
          f"people (mean v36shr {base[m].mean():.1f}, mean model {model.mean():.1f}, mean pooled {pg.mean():.1f}, mean ref {ref[m].mean():.1f}); checked")


if __name__ == "__main__":
    main()
