"""Probe the chronos-forecasting API on a Modal GPU (one-off)."""
import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("chronos-forecasting>=2.0", "pandas", "pyarrow")
vol = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-chronos-probe", image=image)


@app.function(gpu=["L4", "A10G", "L40S", "T4", "A100"], volumes={"/cache": vol}, timeout=900, env={"HF_HOME": "/cache/hf"})
def probe():
    import inspect, chronos, numpy as np, torch
    from chronos import Chronos2Pipeline
    print("chronos", getattr(chronos, "__version__", "?"))
    print(inspect.signature(Chronos2Pipeline.predict))
    print((Chronos2Pipeline.predict.__doc__ or "")[:3000])
    p = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    t = np.sin(np.arange(300) / 20)[None, :].repeat(3, 0) + np.random.rand(3, 300) * 0.1
    t[1, 100:120] = np.nan
    out = p.predict([{"target": t, "future_covariates": {"x": np.arange(300.0, 315.0)}, "past_covariates": {"x": np.arange(300.0)}}],
                    prediction_length=15)
    print(type(out), len(out), out[0].shape)
    print(inspect.signature(Chronos2Pipeline.predict_quantiles))
    vol.commit()


@app.local_entrypoint()
def main():
    probe.remote()
