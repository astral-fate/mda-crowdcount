"""G79: pooled fine-tuning of a NEWER TabPFN generation with the neighbour-estimate columns, camera D hidden
(see experiments/exp_ft_pooled_ne.py). One A100 per case. Tokens are passed per call, never stored.
payload {X, y (log1p), Xq} -> {"plain": log1p preds of the plain model on a 10k context, "ft": log1p preds, "info"}"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn==9.2.0", "pandas")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-tabpfn-ft-pooled-ne", image=image)
FT = dict(epochs=50, learning_rate=1e-5, n_finetune_ctx_plus_query_samples=2048, time_limit=2400,
          early_stopping=True, early_stopping_patience=8, n_estimators_final_inference=8,
          n_inference_subsample_samples=10000, save_checkpoint_interval=10, random_state=0)


@app.function(gpu="A100", volumes={"/cache": cache}, timeout=3600,
              env={"HF_HOME": "/cache/hf", "TABPFN_MODEL_CACHE_DIR": "/cache/tabpfn"})
def one(name: str, blob: bytes, tokens: dict, version: str) -> bytes:
    import os
    import time
    from pathlib import Path
    import numpy as np
    os.environ.update({k: v for k, v in tokens.items() if v})
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNRegressor
    d = pickle.loads(blob)
    X, y, Xq = d["X"], d["y"], d["Xq"]
    mv, out, t0 = ModelVersion(version), {}, time.time()
    idx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)
    m = TabPFNRegressor.create_default_for_version(mv, device="cuda", ignore_pretraining_limits=True, random_state=0)
    m.fit(X[idx], y[idx])
    out["plain"] = np.asarray(m.predict(Xq, output_type="median"))
    print(name, version, "plain done", f"{time.time() - t0:.0f}s", flush=True)
    del m
    torch.cuda.empty_cache()
    ft = FinetunedTabPFNRegressor(device="cuda", model_version=mv, **FT)
    ck = f"/cache/g79/ckpt_{name}_{version}"
    os.makedirs(ck, exist_ok=True)
    ft.fit(X, y, output_dir=Path(ck))
    try:
        out["ft"] = np.asarray(ft.predict(Xq, output_type="median"))
    except TypeError:
        out["ft"] = np.asarray(ft.predict(Xq))
    out["info"] = f"{version} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
    print(name, "ft done", out["info"], flush=True)
    with open(f"/cache/g79/{name}_{version}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    cache.commit()
    return pickle.dumps(out)
