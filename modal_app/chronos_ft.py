"""Fine-tune Chronos-2 per fold on Modal and predict that fold's eval + test tasks.

payload (pickle) = {fold_name: {"train": [series dicts], "eval": [task dicts], "test": [task dicts]}}
series dict: {"target": (T,), "past_covariates": {...}, "future_covariates": {name: None}}  (future known covs)
task dict  : {"key": ..., "target": (T,), "past_covariates": {...}, "future_covariates": {name: (15,)}}
returns {fold: {"zero": {key: (15,)}, "ft": {key: (15,)}, "log": [...]}}; checkpoints saved to
volume mda-chronos-io at /io/ckpt/<run>/<fold>.

usage: modal run modal_app/chronos_ft.py --payload data/cache/chronos_ft_payload.pkl --out data/cache/chronos_ft_pred.pkl --run ft_v1
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chronos-forecasting>=2.0", "pandas", "pyarrow", "peft")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-ft", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3 * 3600, env={"HF_HOME": "/cache/hf"})
def fit_fold(fold: str, blob: bytes, run: str, cfg: dict) -> bytes:
    import time

    import numpy as np
    from chronos import Chronos2Pipeline

    d = pickle.loads(blob)
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")

    def predict(pipe, tasks):
        from collections import defaultdict
        groups = defaultdict(list)  # a batch needs one target shape (multivariate tasks differ in #cameras)
        for t in tasks:
            groups[np.shape(t["target"])[:-1]].append(t)
        out = {}
        for i, chunk in ((i, ts[i:i + 256]) for ts in groups.values() for i in range(0, len(ts), 256)):
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in chunk], prediction_length=15, quantile_levels=[0.5])
            for t, qi in zip(chunk, q):
                out[t["key"]] = qi[..., 0].float().cpu().numpy().reshape(-1)
        return out

    res = {"zero": predict(base, d["eval"] + d["test"])}
    t0 = time.time()
    ckpt = f"/io/ckpt/{run}/{fold}"
    ft = base.fit(d["train"], prediction_length=15, learning_rate=cfg["lr"], num_steps=cfg["steps"],
                  batch_size=cfg["batch"], finetune_mode=cfg["mode"], context_length=cfg["ctx"],
                  min_past=60, output_dir=ckpt, logging_steps=100, save_strategy="no", report_to="none",
                  seed=cfg.get("seed", 42), data_seed=cfg.get("seed", 42))
    ft.save_pretrained(f"{ckpt}/final")
    res["ft"] = predict(ft, d["eval"] + d["test"])
    res["secs"] = time.time() - t0
    res["cfg"] = cfg
    io.commit()
    cache.commit()
    print(fold, "fine-tuned in", round(res["secs"]), "s; saved", ckpt, flush=True)
    return pickle.dumps(res)


@app.local_entrypoint()
def main(payload: str, out: str, run: str = "ft_v1", lr: float = 1e-5, steps: int = 1500, batch: int = 64,
         mode: str = "full", context: int = 360, seed: int = 42):
    from pathlib import Path

    P = pickle.loads(Path(payload).read_bytes())
    cfg = dict(lr=lr, steps=steps, batch=batch, mode=mode, ctx=context, seed=seed)
    folds = list(P)
    results = list(fit_fold.starmap([(f, pickle.dumps(P[f]), run, cfg) for f in folds]))
    Path(out).write_bytes(pickle.dumps({f: pickle.loads(r) for f, r in zip(folds, results)}))
    print("wrote", out)
