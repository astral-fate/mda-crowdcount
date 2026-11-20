"""Zero-shot Chronos-2 forecasts on Modal.

Input : a pickle of tasks [{key, target (n_var, T) float32 w/ NaN, past_covariates {name: (T,)},
        future_covariates {name: (15,)}}]
Output: pickle {key: median forecast (n_var, 15)} for each transform ("raw", "log").
Weights are cached on the `mda-hf-cache` volume; inputs/outputs are also kept on `mda-chronos-io`.

usage: modal run modal_app/chronos_fc.py --tasks data/cache/chronos_tasks_<name>.pkl --out data/cache/chronos_pred_<name>.pkl
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("chronos-forecasting>=2.0", "pandas", "pyarrow")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-fc", image=image)
GPUS = ["L4", "A10G", "L40S", "T4", "A100"]


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3600, env={"HF_HOME": "/cache/hf"})
def run(payload: bytes, name: str) -> bytes:
    from collections import defaultdict

    import numpy as np
    from chronos import Chronos2Pipeline

    tasks = pickle.loads(payload)
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    groups = defaultdict(list)  # Chronos needs one schema (n_variates, covariate keys) per call
    for t in tasks:
        groups[(t["target"].shape[0], tuple(sorted(t.get("future_covariates", {}))))].append(t)
    out = {}
    for transform in ("raw", "log"):
        res = {}
        for (nv, _), ts in groups.items():
            inputs = []
            for t in ts:
                tgt = t["target"].astype("float32")
                d = {"target": np.log1p(np.clip(tgt, 0, None)) if transform == "log" else tgt}
                if t.get("past_covariates"):
                    d["past_covariates"] = t["past_covariates"]
                    d["future_covariates"] = t["future_covariates"]
                inputs.append(d)
            q, _ = pipe.predict_quantiles(inputs, prediction_length=15, quantile_levels=[0.5], batch_size=128)
            for t, qi in zip(ts, q):
                m = qi[..., 0].float().cpu().numpy()  # (n_var, 15)
                res[t["key"]] = np.expm1(m) if transform == "log" else m
        out[transform] = res
        print(transform, "done", len(res), flush=True)
    blob = pickle.dumps(out)
    with open(f"/io/{name}_pred.pkl", "wb") as fh:
        fh.write(blob)
    with open(f"/io/{name}_tasks.pkl", "wb") as fh:
        fh.write(payload)
    io.commit()
    cache.commit()
    return blob


@app.local_entrypoint()
def main(tasks: str, out: str):
    from pathlib import Path

    name = Path(tasks).stem.replace("chronos_tasks_", "")
    blob = run.remote(Path(tasks).read_bytes(), name)
    Path(out).write_bytes(blob)
    print("wrote", out)
