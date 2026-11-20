"""Fine-tune Chronos-2 as a gap filler (one model per fold) and predict that fold's gap tasks.

Training items: every camera series of the fold's training days with its 5 most correlated neighbour cameras
(o1..o5) and prayer features as KNOWN-FUTURE covariates, plus a time-reversed copy of every item, so the same
model fills a gap forward (context before the gap) and backward (context after it).

payload = {fold: {"train": [item], "tasks": [task]}}; returns {fold: {key: (L,) median}}
checkpoints: volume mda-chronos-io /io/ckpt/<run>/<fold>/final
usage: modal run modal_app/chronos_impute_ft.py --payload <pkl> --out <pkl> --run imp_v1
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chronos-forecasting>=2.0", "pandas", "pyarrow", "peft")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-impute-ft", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3 * 3600, env={"HF_HOME": "/cache/hf"})
def fit_fold(fold: str, blob: bytes, run: str, cfg: dict) -> bytes:
    import time
    from collections import defaultdict

    from chronos import Chronos2Pipeline

    d = pickle.loads(blob)
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    t0 = time.time()
    ckpt = f"/io/ckpt/{run}/{fold}"
    ft = base.fit(d["train"], prediction_length=20, learning_rate=cfg["lr"], num_steps=cfg["steps"],
                  batch_size=cfg["batch"], context_length=cfg["ctx"], min_past=30, output_dir=ckpt,
                  logging_steps=100, save_strategy="no", report_to="none", seed=cfg["seed"], data_seed=cfg["seed"])
    ft.save_pretrained(f"{ckpt}/final")
    groups = defaultdict(list)
    for t in d["tasks"]:
        groups[int(t["L"])].append(t)
    out = {}
    for L, ts in groups.items():
        for i in range(0, len(ts), 128):
            chunk = ts[i:i + 128]
            q, _ = ft.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                         for t in chunk], prediction_length=L, quantile_levels=[0.5])
            for t, qi in zip(chunk, q):
                out[t["key"]] = qi[..., 0].float().cpu().numpy().reshape(-1)
    io.commit()
    cache.commit()
    print(fold, "fine-tuned + predicted", len(out), "tasks in", round(time.time() - t0), "s", flush=True)
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str, run: str = "imp_v1", lr: float = 1e-5, steps: int = 1500, batch: int = 64,
         context: int = 240, seed: int = 42):
    from pathlib import Path

    P = pickle.loads(Path(payload).read_bytes())
    cfg = dict(lr=lr, steps=steps, batch=batch, ctx=context, seed=seed)
    folds = list(P)
    res = list(fit_fold.starmap([(f, pickle.dumps(P[f]), run, cfg) for f in folds]))
    Path(out).write_bytes(pickle.dumps({f: pickle.loads(r) for f, r in zip(folds, res)}))
    print("wrote", out)
