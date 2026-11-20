"""Chronos-2 covariate in-context regression ACROSS DAYS for hidden holes (a camera hidden for a whole recording).

Each task = one hidden camera c on one held-out day d. The context is ONE long series built by concatenating, in
time order, c on the other days where c is visible, each with that day's values of day d's visible cameras and
prayer features as covariates; the future covariates are day d's visible cameras + prayer features (known for the
whole day), so Chronos-2 has to learn "c as a function of the visible cameras" from the context.

payload (pickle) = list of {"key", "L", "target" (T,), "past_covariates" {name: (T,)}, "future_covariates" {name: (L,)}}
  (optional "fit": {"items": [...], "steps", "lr", "ctx", "pred"} entries are not used here; see fit_predict)
returns {key: {"q": (L, 3) quantiles 0.1/0.5/0.9}}

usage: modal run modal_app/chronos_hidden.py --payload <pkl> --out <pkl> [--ckpt /io/ckpt/<run>/<fold>/final]
       modal run modal_app/chronos_hidden.py::ft --payload <pkl> --out <pkl> --run <name>   (fine-tune per fold)
"""
import pickle

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chronos-forecasting>=2.0", "pandas", "pyarrow", "peft")
cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
io = modal.Volume.from_name("mda-chronos-io", create_if_missing=True)
app = modal.App("mda-chronos-hidden", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]
QL = [0.1, 0.5, 0.9]


def _predict(pipe, tasks):
    from collections import defaultdict

    groups = defaultdict(list)
    for t in tasks:  # a Chronos-2 batch needs one prediction length and one covariate key set
        groups[(int(t["L"]), tuple(sorted(t["past_covariates"])), tuple(sorted(t["future_covariates"])))].append(t)
    out = {}
    for (L, _, _), ts in groups.items():
        for i in range(0, len(ts), 32):
            chunk = ts[i:i + 32]
            q, _ = pipe.predict_quantiles([{k: t[k] for k in ("target", "past_covariates", "future_covariates")}
                                           for t in chunk], prediction_length=L, quantile_levels=QL)
            for t, qi in zip(chunk, q):
                out[t["key"]] = {"q": qi.reshape(-1, len(QL)).float().cpu().numpy()}
    return out


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3600, env={"HF_HOME": "/cache/hf"})
def predict(blob: bytes, ckpt: str = "") -> bytes:
    from chronos import Chronos2Pipeline

    tasks = pickle.loads(blob)
    pipe = Chronos2Pipeline.from_pretrained(ckpt or "amazon/chronos-2", device_map="cuda")
    out = _predict(pipe, tasks)
    print(len(out), "tasks predicted", flush=True)
    return pickle.dumps(out)


@app.function(gpu=GPUS, volumes={"/cache": cache, "/io": io}, timeout=3 * 3600, env={"HF_HOME": "/cache/hf"})
def fit_fold(fold: str, blob: bytes, run: str, cfg: dict) -> bytes:
    """fine-tune on the fold's training items (never the held-out day), then predict the fold's tasks."""
    import time

    from chronos import Chronos2Pipeline

    d = pickle.loads(blob)
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    out = {}
    if cfg.get("zs"):  # the same tasks zero-shot, for a like-for-like comparison
        zs = _predict(base, [dict(t, key=("zs_" + cfg["run"],) + tuple(t["key"][1:])) for t in d["tasks"]])
        out.update(zs)
    t0 = time.time()
    ckpt = f"/io/ckpt/{run}/{fold}"
    ft = base.fit(d["train"], prediction_length=cfg["pred"], learning_rate=cfg["lr"], num_steps=cfg["steps"],
                  batch_size=cfg["batch"], context_length=cfg["ctx"], min_past=cfg["min_past"], output_dir=ckpt,
                  logging_steps=50, save_strategy="no", report_to="none", seed=cfg["seed"], data_seed=cfg["seed"])
    ft.save_pretrained(f"{ckpt}/final")
    out.update(_predict(ft, [dict(t, key=(cfg["run"],) + tuple(t["key"][1:])) for t in d["tasks"]]))
    io.commit()
    cache.commit()
    print(fold, "fine-tuned + predicted", len(out), "tasks in", round(time.time() - t0), "s", flush=True)
    return pickle.dumps(out)


@app.local_entrypoint()
def main(payload: str, out: str, ckpt: str = ""):
    from pathlib import Path

    tasks = pickle.loads(Path(payload).read_bytes())
    Path(out).write_bytes(predict.remote(pickle.dumps(tasks), ckpt))
    print("wrote", out)


@app.local_entrypoint()
def ft(payload: str, out: str, run: str = "hid_v1", lr: float = 1e-5, steps: int = 500, batch: int = 16,
       context: int = 2048, pred: int = 128, min_past: int = 600, seed: int = 0, zs: bool = True):
    from pathlib import Path

    P = pickle.loads(Path(payload).read_bytes())
    cfg = dict(lr=lr, steps=steps, batch=batch, ctx=context, pred=pred, min_past=min_past, seed=seed, run=run, zs=zs)
    folds = list(P)
    res = list(fit_fold.starmap([(f, pickle.dumps(P[f]), run, cfg) for f in folds]))
    Path(out).write_bytes(pickle.dumps({f: pickle.loads(r) for f, r in zip(folds, res)}))
    print("wrote", out)
