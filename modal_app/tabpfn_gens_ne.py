"""G76 GPU part: fit the six TabPFN generations on one camera-D rehearsal's neighbour-augmented hidden table (G66
features) and return median predictions. One container per rehearsal, run in parallel.
Called from experiments/exp_combo_D.py (payload built locally; tokens passed per call, never stored)."""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn==9.2.0", "pandas")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-tabpfn-gens-ne", image=image)
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


@app.function(gpu="A10G", volumes={"/cache": cache}, timeout=3600,
              env={"HF_HOME": "/cache/hf", "TABPFN_MODEL_CACHE_DIR": "/cache/tabpfn"})
def one(name: str, blob: bytes, tokens: dict) -> bytes:
    import os
    import time
    import numpy as np
    os.environ.update({k: v for k, v in tokens.items() if v})
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    d = pickle.loads(blob)
    out, t0 = {}, time.time()
    for g in GENS:
        m = (TabPFNRegressor(device="cuda", ignore_pretraining_limits=True, random_state=0) if g == "auto" else
             TabPFNRegressor.create_default_for_version(ModelVersion(g), device="cuda", ignore_pretraining_limits=True,
                                                        random_state=0))
        m.fit(d["Xtr"], d["ytr"])
        out[g] = np.concatenate([np.asarray(m.predict(d["Xte"][j:j + 1000], output_type="median"))
                                 for j in range(0, len(d["Xte"]), 1000)])
        print(name, g, f"{time.time() - t0:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()
    cache.commit()
    return pickle.dumps(out)
