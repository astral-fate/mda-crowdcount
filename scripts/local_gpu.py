"""Local-GPU versions of the Modal jobs (Modal credits ran out on 2026-11-02). Same payload / output formats as
modal_app/*, so any script or pipeline stage can switch backend. Sized for a 6 GB card: one job at a time,
chunked prediction, small fine-tune batches. Chronos checkpoints go to models/chronos_ckpt/<run>/<fold>/final.

  python scripts/local_gpu.py tabpfn          --payload P --out O [--version v2|latest]
  python scripts/local_gpu.py chronos_ft      --payload P --out O --run R [--steps 2000 --batch 16 --context 360 --seed 42]
  python scripts/local_gpu.py chronos_impute  --payload P --out O [--ckpt DIR]
  python scripts/local_gpu.py imputer_ft      --payload P --out O --run R [--steps 1500 --batch 16 --context 240]
  python scripts/local_gpu.py chronos_predict --payload P --out O      (payload keys = checkpoint dirs; /io/ckpt/... maps to
                                                                        models/chronos_ckpt/...)
  python scripts/local_gpu.py hidden_ft       --payload P --out O --run R [--steps 400 --seed 0]   (cross-day hidden expert)
"""
import argparse
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models" / "chronos_ckpt"


def _tokens():
    env = ROOT / ".env"  # HF_TOKEN (TabPFN v2 weights) / TABPFN_TOKEN (newer TabPFN); never printed
    for line in env.read_text().splitlines() if env.exists() else []:
        k, _, v = line.partition("=")
        if k.strip() in ("HF_TOKEN", "TABPFN_TOKEN") and v.strip():
            os.environ.setdefault(k.strip(), v.strip())


def tabpfn(payload, out, version="v2", chunk=1000):
    import torch
    _tokens()
    from tabpfn import TabPFNRegressor
    P = pickle.loads(Path(payload).read_bytes())
    res = {}
    t0 = time.time()
    for i, (key, d) in enumerate(P.items()):
        kw = {"n_estimators": d["n_estimators"]} if "n_estimators" in d else {}
        if version == "v2":
            from tabpfn.constants import ModelVersion
            m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", ignore_pretraining_limits=True,
                                                           random_state=d.get("rs", 0), **kw)
        else:
            m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=d.get("rs", 0), **kw)
        Xtr, ytr = d["Xtr"], d["ytr"]
        cap = d.get("max_ctx", 10000)
        if len(Xtr) > cap:
            idx = np.random.default_rng(d.get("seed", 0)).choice(len(Xtr), cap, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        m.fit(Xtr, ytr)
        Xte = d["Xte"]
        res[key] = np.concatenate([np.asarray(m.predict(Xte[j:j + chunk], output_type="median"))
                                   for j in range(0, len(Xte), chunk)])
        del m
        torch.cuda.empty_cache()
        print(f"[{i + 1}/{len(P)}] {key} ctx={len(Xtr)} test={len(Xte)} ({time.time() - t0:.0f}s)", flush=True)
    Path(out).write_bytes(pickle.dumps(res))
    print("wrote", out)


def _predict(pipe, tasks, pred_len=None):
    groups = defaultdict(list)  # one batch = one target shape, one covariate key set, one prediction length
    for t in tasks:
        L = int(t.get("L", pred_len or 15))
        groups[(L, np.shape(t["target"])[:-1], tuple(sorted(t["past_covariates"])))].append(t)
    out = {}
    for (L, _, _), ts in groups.items():
        for i in range(0, len(ts), 64):
            chunk = ts[i:i + 64]
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in chunk], prediction_length=L, quantile_levels=[0.5])
            for t, qi in zip(chunk, q):
                out[t["key"]] = qi[..., 0].float().cpu().numpy().reshape(-1)
    return out


def _pipe(path="amazon/chronos-2"):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(str(path), device_map="cuda")


def chronos_ft(payload, out, run, steps=2000, batch=16, context=360, seed=42, lr=1e-5):
    P = pickle.loads(Path(payload).read_bytes())
    res = {}
    for fold, d in P.items():
        base = _pipe()
        t0 = time.time()
        ck = CKPT / run / fold
        r = {"zero": _predict(base, d["eval"] + d["test"])}
        ft = base.fit(d["train"], prediction_length=15, learning_rate=lr, num_steps=steps, batch_size=batch,
                      context_length=context, min_past=60, output_dir=str(ck), logging_steps=100, save_strategy="no",
                      report_to="none", seed=seed, data_seed=seed)
        ft.save_pretrained(str(ck / "final"))
        r["ft"] = _predict(ft, d["eval"] + d["test"])
        r["secs"] = time.time() - t0
        res[fold] = r
        print(fold, "fine-tuned in", round(r["secs"]), "s ->", ck / "final", flush=True)
    Path(out).write_bytes(pickle.dumps(res))


def chronos_impute(payload, out, ckpt=""):
    tasks = pickle.loads(Path(payload).read_bytes())
    Path(out).write_bytes(pickle.dumps(_predict(_pipe(ckpt or "amazon/chronos-2"), tasks)))
    print("wrote", out)


def imputer_ft(payload, out, run, steps=1500, batch=16, context=240, seed=42, lr=1e-5):
    P = pickle.loads(Path(payload).read_bytes())
    res = {}
    for fold, d in P.items():
        ck = CKPT / run / fold
        ft = _pipe().fit(d["train"], prediction_length=20, learning_rate=lr, num_steps=steps, batch_size=batch,
                         context_length=context, min_past=30, output_dir=str(ck), logging_steps=100,
                         save_strategy="no", report_to="none", seed=seed, data_seed=seed)
        ft.save_pretrained(str(ck / "final"))
        res[fold] = _predict(ft, d["tasks"])
        print(fold, "imputer fine-tuned ->", ck / "final", flush=True)
    Path(out).write_bytes(pickle.dumps(res))


def _predict_q(pipe, tasks, chunk=8):
    """quantiles 0.1 / 0.5 / 0.9 per task, as modal_app/chronos_hidden.py returns them: {key: {"q": (L, 3)}}."""
    groups = defaultdict(list)
    for t in tasks:
        groups[(int(t["L"]), tuple(sorted(t["past_covariates"])), tuple(sorted(t["future_covariates"])))].append(t)
    out = {}
    for (L, _, _), ts in groups.items():
        for i in range(0, len(ts), chunk):
            part = ts[i:i + chunk]
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in part], prediction_length=L, quantile_levels=[0.1, 0.5, 0.9])
            for t, qi in zip(part, q):
                out[t["key"]] = {"q": qi.reshape(-1, 3).float().cpu().numpy()}
    return out


def hidden_ft(payload, out, run, steps=400, batch=32, context=2048, pred=615, min_past=2048, seed=0, lr=1e-5,
              micro=8, zs=False):
    """cross-day Chronos-2 hidden expert (modal_app/chronos_hidden.py::ft) on the local GPU: per fold fine-tune on the
    fold's training items (never the held-out day), then predict its tasks. The 6 GB card takes micro-batches of
    `micro` with gradient accumulation, so the effective batch equals Modal's `batch`."""
    import torch
    P = pickle.loads(Path(payload).read_bytes())
    res = {}
    for fold, d in P.items():
        t0 = time.time()
        base = _pipe()
        r = {}
        if zs:
            r.update(_predict_q(base, [dict(t, key=("zs_" + run,) + tuple(t["key"][1:])) for t in d["tasks"]]))
        ck = CKPT / run / fold
        ft = base.fit(d["train"], prediction_length=pred, learning_rate=lr, num_steps=steps, batch_size=micro,
                      gradient_accumulation_steps=max(1, batch // micro), context_length=context, min_past=min_past,
                      output_dir=str(ck), logging_steps=50, save_strategy="no", report_to="none", seed=seed,
                      data_seed=seed)
        ft.save_pretrained(str(ck / "final"))
        r.update(_predict_q(ft, [dict(t, key=(run,) + tuple(t["key"][1:])) for t in d["tasks"]]))
        res[fold] = r
        del base, ft
        torch.cuda.empty_cache()
        Path(out).write_bytes(pickle.dumps(res))  # partial results survive an interruption
        print(fold, "hidden expert fine-tuned + predicted", len(r), "tasks in", round(time.time() - t0), "s ->",
              ck / "final", flush=True)
    print("wrote", out)


def chronos_predict(payload, out):
    P = pickle.loads(Path(payload).read_bytes())
    res = {}
    for ck, tasks in P.items():
        local = CKPT / ck.split("/ckpt/", 1)[1] if "/ckpt/" in ck else Path(ck)
        res[ck] = _predict(_pipe(local), tasks)
        print(ck, len(res[ck]), "tasks", flush=True)
    Path(out).write_bytes(pickle.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["tabpfn", "chronos_ft", "chronos_impute", "imputer_ft", "chronos_predict",
                                    "hidden_ft"])
    ap.add_argument("--payload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v2")
    ap.add_argument("--run", default="local")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--context", type=int)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.job == "tabpfn":
        tabpfn(a.payload, a.out, a.version)
    elif a.job == "chronos_ft":
        chronos_ft(a.payload, a.out, a.run, a.steps or 2000, a.batch, a.context or 360, a.seed)
    elif a.job == "chronos_impute":
        chronos_impute(a.payload, a.out, a.ckpt)
    elif a.job == "imputer_ft":
        imputer_ft(a.payload, a.out, a.run, a.steps or 1500, a.batch, a.context or 240, a.seed)
    elif a.job == "hidden_ft":  # defaults = the Modal run hidf1 (full day: 615-minute prediction)
        hidden_ft(a.payload, a.out, a.run, a.steps or 400, 32, a.context or 2048, seed=a.seed)
    else:
        chronos_predict(a.payload, a.out)
