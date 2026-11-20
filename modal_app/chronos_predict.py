"""Predict-only Chronos-2 from saved fine-tuned checkpoints (volume mda-chronos-io), e.g. to try a longer context
without re-training. payload = {checkpoint_path: [task]} (task: key, target (n,) or (k, n), past/future covariates);
returns {checkpoint_path: {key: (15,) median}}.
usage: modal run modal_app/chronos_predict.py --payload <pkl> --out <pkl>
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chronos-forecasting>=2.0", "pandas", "pyarrow", "peft")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-predict", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3600, env={"HF_HOME": "/cache/hf"})
def predict(ckpt: str, blob: bytes) -> bytes:
    from collections import defaultdict

    import numpy as np
    from chronos import Chronos2Pipeline

    tasks = pickle.loads(blob)
    pipe = Chronos2Pipeline.from_pretrained(ckpt, device_map="cuda")
    groups = defaultdict(list)
    for t in tasks:
        groups[(np.shape(t["target"])[:-1], tuple(sorted(t["past_covariates"])))].append(t)
    out = {}
    for ts in groups.values():
        for i in range(0, len(ts), 256):
            chunk = ts[i:i + 256]
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in chunk], prediction_length=15, quantile_levels=[0.5])
            for t, qi in zip(chunk, q):
                out[t["key"]] = qi[..., 0].float().cpu().numpy().reshape(-1)
    print(ckpt, len(out), "tasks", flush=True)
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str):
    from pathlib import Path

    P = pickle.loads(Path(payload).read_bytes())
    keys = list(P)
    res = list(predict.starmap([(k, pickle.dumps(P[k])) for k in keys]))
    Path(out).write_bytes(pickle.dumps({k: pickle.loads(r) for k, r in zip(keys, res)}))
    print("wrote", out)
