"""TabPFN regression (pretrained, in-context) for the hidden camera, on Modal GPU.

payload = {key: {"Xtr": (n, f) float32, "ytr": (n,) log1p target, "Xte": (m, f)}}
returns {key: median prediction (m,) in log1p space}

usage: modal run modal_app/tabpfn_hidden.py --payload data/cache/tabpfn_hidden_payload.pkl --out data/cache/tabpfn_hidden_pred.pkl
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn", "pandas")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-tabpfn-hidden", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": cache}, timeout=3600,
              env={"HF_HOME": "/cache/hf", "TABPFN_MODEL_CACHE_DIR": "/cache/tabpfn"},
              )
def run(blob: bytes, tokens: dict, version: str = "v2") -> bytes:
    import os

    import numpy as np
    os.environ.update({k: v for k, v in tokens.items() if v})
    import tabpfn
    from tabpfn import TabPFNRegressor

    print("tabpfn", getattr(tabpfn, "__version__", "?"), flush=True)
    P = pickle.loads(blob)
    out = {}
    for key, d in P.items():
        if version == "v2":  # TabPFN-v2 weights come from huggingface.co/Prior-Labs/TabPFN-v2-reg (HF_TOKEN)
            from tabpfn.constants import ModelVersion
            kw = {"n_estimators": d["n_estimators"]} if "n_estimators" in d else {}
            m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda",
                                                           ignore_pretraining_limits=True, random_state=d.get("rs", 0), **kw)
        else:  # optional per-case "rs" (random_state: seed ensembles) and "n_estimators"
            kw = {"n_estimators": d["n_estimators"]} if "n_estimators" in d else {}
            m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=d.get("rs", 0), **kw)
        Xtr, ytr = d["Xtr"], d["ytr"]
        cap = d.get("max_ctx", 10000)  # context size; newer TabPFN versions handle larger tables
        if len(Xtr) > cap:
            idx = np.random.default_rng(d.get("seed", 0)).choice(len(Xtr), cap, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        m.fit(Xtr, ytr)
        Xte = d["Xte"]
        out[key] = np.concatenate([np.asarray(m.predict(Xte[i:i + 4000], output_type="median"))
                                   for i in range(0, len(Xte), 4000)])  # chunked: large test sets
        print("done", key, len(Xtr), flush=True)
    cache.commit()
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str, version: str = "v2"):
    from pathlib import Path

    env = Path(__file__).parents[1] / ".env"  # HF_TOKEN / TABPFN_TOKEN live in .env, never in code
    tokens = {}
    for line in env.read_text().splitlines() if env.exists() else []:
        k, _, v = line.partition("=")
        if k.strip() in ("HF_TOKEN", "TABPFN_TOKEN"):
            tokens[k.strip()] = v.strip()
    res = run.remote(Path(payload).read_bytes(), tokens, version)
    Path(out).write_bytes(res)
    print("wrote", out)
