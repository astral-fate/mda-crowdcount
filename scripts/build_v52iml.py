"""v52iml / v52imlsat (LEVEL-MATCHED variant of v51im, which scored 0.723 because the other-day model carried
Saturday's lower camera-B level to Friday): the other-day prediction is rescaled to the current model's afternoon mean
before mixing, so it contributes SHAPE only (rehearsal from 14:00: Sat->Fri 0.911, Fri->Sat 0.979 vs production).
Original v51im notes follow.
v51im / v51imsat: hidden cameras from 14:00 = 0.5 x current hidden model + 0.5 x a TabPFN v2 trained ONLY on the OTHER
test day, where cameras I-M exist (G47). Before 14:00 (no I-M) the current rows stay.

Rehearsal (experiments/exp_im_transfer.py; cameras visible on both test days pretended hidden), MAE vs production
from 14:00:  Sat19 -> Fri18  0.857 (5/5 cameras better)   |   Fri18 -> Sat19  0.940 (4/5 better)
  Friday  cam_B, cam_G : other-day model trained on Saturday 19 (B 249, G 230 released rows), inputs = cameras visible
                         on BOTH days (A, C, E, F, H, I-M; never B, G, D). Final row = 0.7 x mix + 0.3 ref (v36shr shrink).
  Saturday cam_D       : other-day model trained on Friday 18 (D 259 rows); final row = mix (no shrink, as v43gsat).
  current model = the rows of v47 (six TabPFN generations; Friday rows un-shrunk back to the model value first).
  v51im    = v47 with Friday B/G rows from 14:00 replaced (public test)
  v51imsat = v51im + Saturday D rows from 14:00 replaced (final-pick candidate)
Hidden holes may use the whole released table, including the other test day (allowed; other test day already used).
  MDA_GPU=local python scripts/build_v51im.py
"""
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
from common import ALL_CAMS, load, plaza_profile, wide  # noqa: E402
from features import hidden_feats, hidden_rows  # noqa: E402
from exp_perday_median import regressor, predict  # noqa: E402

FRI, SAT, START = "20260918_1100", "20260919_1100", 840
NEVER = {"cam_B", "cam_G", "cam_D"}
SUB = ROOT / "submissions"


def other_day_pred(m, W_tr, W_te, rec, prof, src, dst, tgt, mins):
    vis = [c for c in ALL_CAMS if c not in NEVER and c in W_te[src].columns and c in W_te[dst].columns]
    f = hidden_feats(vis)
    W_all = {**W_tr, src: W_te[src], dst: W_te[dst]}
    ctx = T.build_hidden(W_all, rec, prof, [src], tgt, vis)
    te_ = hidden_rows(W_te[dst], tgt, vis, prof, T.weekday_of(rec, dst), with_target=False).reindex(mins)
    p = np.clip(np.expm1(predict(m, ctx[f].values.astype("float32"), np.log1p(ctx.y.values).astype("float32"),
                                 te_[f].values.astype("float32"))), 0, None)
    print(f"  {tgt} on {dst[4:8]}: other-day context {len(ctx)} rows from {src[4:8]}, inputs {len(vis)} cameras", flush=True)
    return p


def write(name, p, parent_cfg, msg):
    p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{parent_cfg}.yaml", encoding="utf-8"))
    cfg.update(name=name, built_by="scripts/build_v52iml.py", submit={"message": msg})
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
    assert r.returncode == 0, f"{name} check failed"


def main():
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    holes = te[te.id.notna()]
    h = holes.set_index("id")
    ref = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv").set_index("id").people.reindex(h.index)
    base = pd.read_csv(SUB / "v47.csv").set_index("id").people.reindex(h.index)
    m = regressor("v2")
    p = base.copy()
    plan = [(SAT, FRI, "cam_B", 0.3), (SAT, FRI, "cam_G", 0.3), (FRI, SAT, "cam_D", 0.0)]
    for src, dst, tgt, shrink in plan:
        sel = holes[(holes.recording == dst) & (holes.kind == "hidden") & (holes.unit == tgt)]
        late = sel[sel.minute_of_day >= START]
        od = other_day_pred(m, W_tr, W_te, rec, prof, src, dst, tgt, late.minute_of_day.values)
        cur_model = (base[late.id] - shrink * ref[late.id]) / (1 - shrink)       # un-shrink v47 back to the model
        od = od * (cur_model.mean() / max(od.mean(), 1e-6))                         # level-matched: shape only
        mix = 0.5 * cur_model.values + 0.5 * od
        p[late.id] = (1 - shrink) * mix + shrink * ref[late.id].values
        print(f"  {tgt} {dst[4:8]}: {len(late)} of {len(sel)} hidden rows from 14:00 replaced; mean current {cur_model.mean():.1f}, "
              f"other-day {od.mean():.1f}, mean |shift| {np.abs(p[late.id] - base[late.id]).mean():.2f}", flush=True)
        if dst == FRI:
            fri_done = p.copy()
    q = base.copy()
    mf = (h.recording == FRI) & (h.kind == "hidden")
    q[mf] = fri_done[mf]
    write("v52iml", q, "v47", "v52iml: v47 with FRIDAY hidden B/G from 14:00 = 0.5 x current + 0.5 x LEVEL-MATCHED TabPFN v2 "
                              "trained on Saturday 19 only (cameras I-M; shape only, current level kept); 0.3 shrink kept")
    write("v52imlsat", p, "v47", "v52imlsat: v52iml + SATURDAY hidden D from 14:00 = 0.5 x current + 0.5 x LEVEL-MATCHED "
                                  "TabPFN v2 trained on Friday 18 only. Final candidate only if v52iml wins")
    for n in ("v52iml", "v52imlsat"):
        x = pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)
        print(n, "rows changed vs v47:", h[(x - base).abs() > 1e-3].groupby(["recording", "kind", "unit"]).size().to_dict())


if __name__ == "__main__":
    main()
