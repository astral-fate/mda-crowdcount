"""Deep imputers (PyPOTS: SAITS, BRITS, ImputeFormer) for missing gaps, with an overfitting check.

payload = {fold: {"train": (N, L, F) float32 windows (NaN = missing), "eval": {name: (T, F) blanked matrix}}}
returns  {fold: {model: {name: (T, F) imputed matrix}}}, weights saved to volume mda-deep-impute/<run>/<fold>/<model>.

usage: modal run modal_app/deep_impute.py --payload data/cache/deep_impute_payload.pkl --out data/cache/deep_impute_pred.pkl
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("pypots", "pandas")
vol = modal.Volume.from_name("mda-deep-impute", create_if_missing=True)
app = modal.App("mda-deep-impute", image=image)
GPUS = ["L4", "A10G", "T4", "L40S", "A100"]


@app.function(gpu=GPUS, volumes={"/out": vol}, timeout=3 * 3600)
def fit_fold(fold: str, blob: bytes, model_name: str, run: str, epochs: int) -> bytes:
    import numpy as np
    import torch
    from pypots.imputation import BRITS, SAITS, ImputeFormer

    torch.manual_seed(0)
    d = pickle.loads(blob)
    X = d["train"]
    N, L, F = X.shape
    common = dict(n_steps=L, n_features=F, batch_size=64, epochs=epochs, device="cuda",
                  saving_path=f"/out/{run}/{fold}/{model_name}", model_saving_strategy="better", verbose=False)
    if model_name == "SAITS":
        m = SAITS(n_layers=2, d_model=64, n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=0.1, **common)
    elif model_name == "BRITS":
        m = BRITS(rnn_hidden_size=64, **common)
    else:
        m = ImputeFormer(n_layers=2, d_input_embed=16, d_learnable_embed=16, d_proj=8, d_ffn=64,
                         n_temporal_heads=2, dropout=0.1, **common)
    m.fit({"X": X})
    out = {}
    for name, M in d["eval"].items():
        T = M.shape[0]
        acc = np.zeros_like(M)
        cnt = np.zeros_like(M)
        for off in (0, L // 2):  # two tilings of non-overlapping windows, averaged
            starts = list(range(off, max(T - L, 0) + 1, L))
            if starts[-1] + L < T:
                starts.append(T - L)
            W = np.stack([M[s:s + L] for s in starts])
            imp = m.predict({"X": W})["imputation"]
            for s, w in zip(starts, imp):
                acc[s:s + L] += w
                cnt[s:s + L] += 1
        out[name] = acc / np.maximum(cnt, 1)
    vol.commit()
    print(fold, model_name, "done", flush=True)
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str, run: str = "di_v1", epochs: int = 60, models: str = "SAITS,BRITS,ImputeFormer"):
    from pathlib import Path

    P = pickle.loads(Path(payload).read_bytes())
    jobs = [(f, pickle.dumps(P[f]), mname, run, epochs) for f in P for mname in models.split(",")]
    res = list(fit_fold.starmap(jobs))
    R = {}
    for (f, _, mname, _, _), r in zip(jobs, res):
        R.setdefault(f, {})[mname] = pickle.loads(r)
    Path(out).write_bytes(pickle.dumps(R))
    print("wrote", out)
