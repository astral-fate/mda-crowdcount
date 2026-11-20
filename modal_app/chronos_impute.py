"""Chronos-2 as a covariate-conditioned, two-directional gap filler for missing holes.

For a gap of length L in camera c, the forward task's context is c before the gap, and the OTHER cameras are
covariates: past values before the gap and KNOWN future values inside the gap (they are observed there).
The backward task is the same on reversed time (context = c after the gap). Chronos-2 handles both zero-shot;
`ckpt` optionally points at a fine-tuned checkpoint on the mda-chronos-io volume.

payload (pickle) = list of {"key", "L", "target" (T,), "past_covariates" {name: (T,)}, "future_covariates" {name: (L,)}}
returns {key: (L,) median}

usage: modal run modal_app/chronos_impute.py --payload <pkl> --out <pkl> [--ckpt /io/ckpt/<run>/<fold>/final]
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chronos-forecasting>=2.0", "pandas", "pyarrow", "peft")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-impute", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3600, env={"HF_HOME": "/cache/hf"})
def predict(blob: bytes, ckpt: str = "") -> bytes:
    from collections import defaultdict

    from chronos import Chronos2Pipeline

    tasks = pickle.loads(blob)
    pipe = Chronos2Pipeline.from_pretrained(ckpt or "amazon/chronos-2", device_map="cuda")
    by_len = defaultdict(list)
    for t in tasks:  # a Chronos-2 batch needs one prediction length and one covariate key set
        by_len[(int(t["L"]), tuple(sorted(t["past_covariates"])))].append(t)
    out = {}
    for (L, _), ts in by_len.items():
        for i in range(0, len(ts), 128):
            chunk = ts[i:i + 128]
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in chunk], prediction_length=L, quantile_levels=[0.5])
            for t, qi in zip(chunk, q):
                out[t["key"]] = qi[..., 0].float().cpu().numpy().reshape(-1)
    print(len(out), "tasks predicted", flush=True)
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str, ckpt: str = ""):
    from pathlib import Path

    tasks = pickle.loads(Path(payload).read_bytes())
    Path(out).write_bytes(predict.remote(pickle.dumps(tasks), ckpt))
    print("wrote", out)
