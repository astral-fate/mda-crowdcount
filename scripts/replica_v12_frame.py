"""Replica frame with the v12 blend rebuilt from replica columns (r11: TabPFN hidden w/o mask + chronos_ms;
r12: masked GBMs / TabPFN forecast+hf), for post-processing experiments."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_replica as S

W12 = {"forecast": {"tabpfn_v2_12": 0.9, "tabpfn_latest_12": 0.1},
       "hidden": {"tabpfn_latest": 0.8, "tabpfn_v2": 0.1, "gbm_12": 0.1},
       "hidden-future": {"gbm_12": 0.9, "tabpfn_latest_12": 0.1},
       "missing": {"gbm_12": 0.5, "tabpfn_latest": 0.2, "chronos_ms": 0.3}}


def v12_frame():
    a = S.frame("r11", extra=[("chronos_ms", "chronos_ms.csv", "chronos_ms")])
    b = S.frame("r12").set_index("id")
    for c in ("gbm", "tabpfn_v2", "tabpfn_latest"):
        a[c + "_12"] = a.id.map(b[c])
    a["v12"] = 0.0
    for k, w in W12.items():
        m = a.kind == k
        a.loc[m, "v12"] = sum(wi * a.loc[m, c] for c, wi in w.items())
    return a
