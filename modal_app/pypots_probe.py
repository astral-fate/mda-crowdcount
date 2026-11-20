import modal
image = modal.Image.debian_slim(python_version="3.11").pip_install("pypots", "pandas")
app = modal.App("mda-pypots-probe", image=image)

@app.function(timeout=900)
def probe():
    import inspect, pypots, pypots.imputation as I
    print("pypots", pypots.__version__)
    names = [n for n in dir(I) if n[0].isupper()]
    print(names)
    for n in ("SAITS", "BRITS", "GRIN", "SPIN", "CSDI", "TimesNet", "ImputeFormer"):
        if hasattr(I, n):
            print(n, inspect.signature(getattr(I, n).__init__))
    print(inspect.signature(I.SAITS.fit), inspect.signature(I.SAITS.predict))

@app.local_entrypoint()
def main():
    probe.remote()
