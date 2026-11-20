import modal
image = modal.Image.debian_slim(python_version="3.11").pip_install("chronos-forecasting>=2.0", "pandas", "pyarrow")
app = modal.App("mda-chronos-probe-fit", image=image)

@app.function(timeout=600)
def probe():
    import inspect
    from chronos import Chronos2Pipeline
    print(inspect.signature(Chronos2Pipeline.fit))
    print((Chronos2Pipeline.fit.__doc__ or "")[:5000])
    print([m for m in dir(Chronos2Pipeline) if not m.startswith("_")])

@app.local_entrypoint()
def main():
    probe.remote()
