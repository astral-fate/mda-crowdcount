import modal
image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn")
app = modal.App("mda-tabpfn-probe", image=image)

@app.function(timeout=600)
def probe():
    import inspect, pkgutil, tabpfn
    for mi in pkgutil.walk_packages(tabpfn.__path__, "tabpfn."):
        try:
            src = inspect.getsource(__import__(mi.name, fromlist=["x"]))
        except Exception:
            continue
        for l in src.splitlines():
            if ("Prior-Labs/" in l or "_HF_REPOS" in l or "def get_cached_token" in l or "TABPFN_TOKEN" in l
                    or "HF_TOKEN" in l):
                print(mi.name, "|", l.strip()[:160])

@app.local_entrypoint()
def main():
    probe.remote()
