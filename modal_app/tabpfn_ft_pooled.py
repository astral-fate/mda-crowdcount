"""G68: pooled fine-tuning of TabPFN v2 for camera D hidden (see experiments/exp_ft_pooled_D.py). One A100 per rehearsal.
payload = {name: {X, y (log1p), Xq, ...}}  ->  {name: {"pool_plain": log1p preds, "ft_pool": log1p preds, "info": str}}
Run with the aselmarghni workspace (profile 'third'):
  MODAL_CONFIG_PATH=.secrets/modal_aselmarghni.toml MODAL_PROFILE=third python -m modal run --detach modal_app/tabpfn_ft_pooled.py
  If the local client dies: modal volume get mda-hf-cache g68/ data/cache/g68/
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn==9.2.0", "pandas")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-tabpfn-ft-pooled", image=image)
FT = dict(epochs=50, learning_rate=1e-5, n_finetune_ctx_plus_query_samples=2048, time_limit=2400,
          early_stopping=True, early_stopping_patience=8, n_estimators_final_inference=8,
          n_inference_subsample_samples=10000, save_checkpoint_interval=10, random_state=0)


@app.function(gpu="A100", volumes={"/cache": cache}, timeout=3600,
              env={"HF_HOME": "/cache/hf", "TABPFN_MODEL_CACHE_DIR": "/cache/tabpfn"})
def one(name: str, blob: bytes, tokens: dict) -> bytes:
    import os, time
    from pathlib import Path
    import numpy as np
    os.environ.update({k: v for k, v in tokens.items() if v})
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNRegressor
    d = pickle.loads(blob)
    X, y, Xq = d["X"], d["y"], d["Xq"]
    rng = np.random.default_rng(0)
    out, t0 = {}, time.time()
    # plain TabPFN v2 on a random 10k pool context (G24 'pool' variant)
    idx = rng.choice(len(X), min(10000, len(X)), replace=False)
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", ignore_pretraining_limits=True,
                                                   random_state=0)
    m.fit(X[idx], y[idx])
    out["pool_plain"] = np.asarray(m.predict(Xq, output_type="median"))
    print(name, "plain done", f"{time.time() - t0:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()
    # fine-tuned TabPFN v2 on the whole pool
    ft = FinetunedTabPFNRegressor(device="cuda", model_version=ModelVersion.V2, **FT)
    ck = f"/cache/g68/ckpt_{name}"  # interval + best checkpoints (tabpfn.finetuning format) -> pushed to HF later
    os.makedirs(ck, exist_ok=True)
    ft.fit(X, y, output_dir=Path(ck))
    torch.save(ft.finetuned_inference_regressor_.models_[0].state_dict(), f"{ck}/final_state_dict.pt")
    cache.commit()
    try:
        out["ft_pool"] = np.asarray(ft.predict(Xq, output_type="median"))
    except TypeError:
        out["ft_pool"] = np.asarray(ft.predict(Xq))
    out["info"] = f"{time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
    print(name, "ft done", out["info"], flush=True)
    os.makedirs("/cache/g68", exist_ok=True)  # also kept on the volume: survives a lost local client (--detach)
    with open(f"/cache/g68/{name}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    cache.commit()
    return pickle.dumps(out)


@app.local_entrypoint()
def main():
    from pathlib import Path
    root = Path(__file__).parents[1]
    tokens = {}
    for line in (root / ".env").read_text().splitlines():  # HF_TOKEN / TABPFN_TOKEN live in .env, never in code
        k, _, v = line.partition("=")
        if k.strip() in ("HF_TOKEN", "TABPFN_TOKEN"):
            tokens[k.strip()] = v.strip()
    pay = pickle.loads((root / "data" / "cache" / "ft_pooled_D_payload.pkl").read_bytes())
    names = list(pay)
    res = {}
    for name, r in zip(names, one.map(names, [pickle.dumps(pay[n]) for n in names], [tokens] * len(names),
                                      return_exceptions=True)):
        if isinstance(r, Exception):
            print(name, "FAILED", type(r).__name__, str(r)[:300])
            continue
        res[name] = pickle.loads(r)
        print(name, "ok", res[name]["info"])
    (root / "data" / "cache" / "ft_pooled_D_pred.pkl").write_bytes(pickle.dumps(res))
    print("wrote ft_pooled_D_pred.pkl for", list(res))
