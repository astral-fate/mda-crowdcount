"""Thin sklearn-style wrapper around LimiX (code: F:/limix/LimiX, weights: F:/limix)."""
import os, sys
import numpy as np
for k, v in dict(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29500").items():
    os.environ.setdefault(k, v)
LIMIX = "F:/limix/LimiX"
CKPT = {"16M": "F:/limix/LimiX-1_16M.ckpt", "2M": "F:/limix/LimiX-1_2M.ckpt",
        "L2": "F:/limix/LimiX-2.ckpt"}
if LIMIX not in sys.path:
    sys.path.insert(0, LIMIX)


class LimiXReg:
    def __init__(self, size="16M"):
        import torch
        from inference.predictor import LimiXPredictor
        if size == "L2":  # no C compiler on this machine for triton kernels: use the torch RMSNorm path
            import model.v2_0.loading as L
            if not getattr(L, "_patched", False):
                orig = L.build_model

                def torch_norm(c):
                    if isinstance(c, dict):
                        return {k: ("torch" if k == "rmsnorm_impl" else torch_norm(v)) for k, v in c.items()} | (
                            {"rmsnorm_impl": "torch"} if "nlayers" in c else {})
                    if isinstance(c, list):
                        return [torch_norm(v) for v in c]
                    return c
                L.build_model = lambda config: orig(torch_norm(config))
                L._patched = True
        cfg = "reg_default_noretrieval_v2.json" if size == "L2" else "reg_default_noretrieval.json"
        self.m = LimiXPredictor(device=torch.device("cuda"), model_path=CKPT[size],
                                inference_config=os.path.join(LIMIX, "config", cfg))

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, Xte, output_type=None):
        return np.asarray(self.m.predict(self.X, self.y, Xte, task_type="Regression")).reshape(-1)
