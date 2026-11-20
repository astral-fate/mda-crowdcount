"""Benchmark TabPFN on the local GPU with real payload cases (hidden ~2k ctx, forecast 10k ctx, forecast 30k ctx)."""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
root = Path(__file__).parents[1]
for line in (root / ".env").read_text().splitlines():
    k, _, v = line.partition("=")
    if k in ("HF_TOKEN", "TABPFN_TOKEN"):
        os.environ[k] = v.strip()
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

P = pickle.load(open(root / "data/cache/push_bag.pkl", "rb"))
G = pickle.load(open(root / "data/cache/push_big.pkl", "rb"))
cases = [("hidden", next(k for k in P if k.startswith("hidx")), P), ("forecast 10k", next(k for k in P if k.startswith("fc|")), P),
         ("forecast 30k", next(iter(G)), G)]
for version in ("v2", "latest"):
    for name, key, src in cases:
        d = src[key]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            m = (TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", ignore_pretraining_limits=True)
                 if version == "v2" else TabPFNRegressor(device="cuda", ignore_pretraining_limits=True))
            m.fit(d["Xtr"], d["ytr"])
            Xte = d["Xte"]
            p = np.concatenate([m.predict(Xte[i:i + 2000], output_type="median") for i in range(0, len(Xte), 2000)])
            print(f"{version:6s} {name:13s} ctx {len(d['Xtr']):6d} test {len(Xte):5d} feats {Xte.shape[1]:3d} | "
                  f"{time.time() - t:6.1f}s  peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB  OK", flush=True)
        except Exception as e:
            print(f"{version:6s} {name:13s} FAILED after {time.time() - t:.1f}s: {type(e).__name__}: {str(e)[:120]}", flush=True)
