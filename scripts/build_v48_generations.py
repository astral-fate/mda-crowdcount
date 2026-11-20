"""Six TabPFN generations for the FORECAST and MISSING TabPFN members (follows the public wins of dp_hid6 / dp_hfgbm).

Inputs = the exact production payload (data/preds/v10/tabpfn_payload.pkl, keys fc|<day> and ms|<day>). The payload
has no id order, so the test rows are rebuilt with the production code (src/pipeline.py stage_tabpfn) and must match
the saved features exactly before anything is used. Control: refits of v2 / auto must reproduce the production
columns of data/preds/v27ms/tabpfn.csv.
  v48ms = v47 with missing   += 0.4 x (six-generation mean - tabpfn_latest)   [v27ms missing: gbm .4 / latest .4 / chronos .2]
  v49fc = v47 with forecast  += 0.4 x (six-generation mean - tabpfn_v2)       [v27ms forecast: gbm .1 / FM .5 / v2 .4]
Both days. Offline evidence: missing -0.003 (G45, 6/8 rounds); forecast untested offline (cross-day forecast rankings
are unreliable, G44), so v49fc is a pure public test.
  MDA_GPU=local python scripts/build_v48_generations.py
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import lowrank  # noqa: E402
import train as T  # noqa: E402
from common import load, plaza_profile, wide  # noqa: E402
from features import FC_FEATS, MS_FEATS_V2, forecast_rows, missing_rows  # noqa: E402
from pipeline import hole_gaps  # noqa: E402
from build_v43gen import GENS  # noqa: E402

SUB = ROOT / "submissions"


def raw_predict(gen, d, chunk=1000):
    """median prediction on the payload's own target scale (no expm1 / clipping), as scripts/local_gpu.py does."""
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    m = (TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=0) if gen == "auto" else
         TabPFNRegressor.create_default_for_version(ModelVersion(gen), device="cuda", ignore_pretraining_limits=True,
                                                    random_state=0))
    m.fit(d["Xtr"], d["ytr"])
    p = np.concatenate([np.asarray(m.predict(d["Xte"][j:j + chunk], output_type="median"))
                        for j in range(0, len(d["Xte"]), chunk)])
    del m
    torch.cuda.empty_cache()
    return p


def rebuild(te, rec, W_te, prof):
    """{key: (ids, offset lref, rebuilt Xte)} exactly as stage_tabpfn builds them."""
    holes = te[te.id.notna()]
    out = {}
    for r, W in W_te.items():
        wd = T.weekday_of(rec, r)
        H = holes[holes.recording == r]
        parts, ids = [], []
        for now, gg in H[H.kind == "forecast"].groupby("now_minute_of_day"):
            Wn = W.copy()
            Wn.loc[Wn.index > now, :] = np.nan
            d = forecast_rows(Wn, [int(now)], list(gg.unit.unique()), prof, wd, with_target=False)
            d = d.set_index([d.cam, (d.now + d.h).astype(int)]).reindex(
                pd.MultiIndex.from_arrays([gg.unit.values, gg.minute_of_day.values.astype(int)]))
            parts.append(d)
            ids.append(gg.id.values)
        te_fc = pd.concat(parts)
        out[f"fc|{r}"] = (np.concatenate(ids), te_fc.lref.values, te_fc[FC_FEATS].values.astype("float32"))
        M = H[H.kind == "missing"]
        d = missing_rows(W, hole_gaps(M.sort_values(["unit", "minute_of_day"])), prof, wd, LR=lowrank.complete(W))
        d = d.merge(M[["id", "unit", "minute_of_day"]].rename(columns={"unit": "cam"}), on=["cam", "minute_of_day"])
        out[f"ms|{r}"] = (d.id.values, d.lref.values, d[MS_FEATS_V2].values.astype("float32"))
    return out


def main():
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    prof = plaza_profile(W_tr)
    payload = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))
    prod = pd.read_csv(ROOT / "data" / "preds" / "v27ms" / "tabpfn.csv").set_index("id")
    rb = rebuild(te, rec, W_te, prof)
    rows = []
    for key, (ids, lref, Xre) in rb.items():
        d = payload[key]
        same = np.allclose(np.nan_to_num(Xre, nan=-999), np.nan_to_num(d["Xte"], nan=-999), atol=1e-4)
        print(f"{key}: {len(ids)} holes, rebuilt features match the production payload: {same}", flush=True)
        assert same, f"{key}: rebuilt test rows differ from the payload; id order unknown"
        preds = {g: np.clip(np.expm1(lref + raw_predict(g, d)), 0, None) for g in GENS}  # target = log change
        df = pd.DataFrame(preds, index=ids)
        e2 = (df.v2 - prod.tabpfn_v2.reindex(ids)).abs()
        el = (df.auto - prod.tabpfn_latest.reindex(ids)).abs()
        lvl = prod.tabpfn_v2.reindex(ids).mean()
        print(f"  control: v2 mean |diff| {e2.mean():.3f} (level {lvl:.1f}), auto {el.mean():.3f}", flush=True)
        assert e2.mean() < 0.02 * lvl + 0.2 and el.mean() < 0.02 * lvl + 0.2, "refit does not reproduce production"
        rows.append(df.assign(key=key))
    G = pd.concat(rows)
    G["equal_all"] = G[GENS].mean(axis=1)
    G.reset_index(names="id").to_csv(ROOT / "data" / "cache" / "v48_fc_ms_generations.csv", index=False)
    holes = te[te.id.notna()].set_index("id")
    base = pd.read_csv(SUB / "v47.csv").set_index("id").people.reindex(holes.index)
    for name, kind, col in (("v48ms", "missing", "tabpfn_latest"), ("v49fc", "forecast", "tabpfn_v2")):
        ids = holes.index[holes.kind == kind]
        p = base.copy()
        p[ids] = base[ids] + 0.4 * (G.equal_all.reindex(ids) - prod[col].reindex(ids))
        p.clip(lower=0).round(3).rename("people").reset_index().to_csv(SUB / f"{name}.csv", index=False)
        cfg = yaml.safe_load(open(ROOT / "configs" / "v47.yaml", encoding="utf-8"))
        cfg.update(name=name, built_by="scripts/build_v48_generations.py",
                   submit={"message": f"{name}: v47 with the {kind} TabPFN member (.4) = equal mean of six TabPFN generations, both days"})
        yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
        (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, capture_output=True)
        d = (p - base).abs()
        print(f"{name}: {int((d > 1e-3).sum())} {kind} rows changed, mean |shift| {d[ids].mean():.2f} people, "
              f"stray {int(((d > 1e-3) & (holes.kind != kind)).sum())}, check {'ok' if r.returncode == 0 else 'FAILED'}")


if __name__ == "__main__":
    main()
