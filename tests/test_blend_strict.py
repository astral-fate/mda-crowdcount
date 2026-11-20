"""audit 2026-11-07: stage_blend renormalised over available model columns and fell back to gbm/reference silently,
so a candidate with a failed model looked like a different recipe. Strict mode must refuse."""
import numpy as np
import pandas as pd
import pytest


def frame():
    return pd.DataFrame({"kind": ["forecast"] * 3, "gbm": [10.0, 20.0, 30.0], "tabpfn": [12.0, np.nan, 32.0]})


def test_blend_rows_lenient_renormalises():
    import pipeline as P
    d = frame()
    out = P.blend_rows(d, d.kind == "forecast", {"gbm": 0.5, "tabpfn": 0.5}, strict=False)
    assert np.allclose(out, [11.0, 20.0, 31.0])


def test_blend_rows_strict_refuses_missing_model_output():
    import pipeline as P
    d = frame()
    with pytest.raises(ValueError, match="tabpfn"):
        P.blend_rows(d, d.kind == "forecast", {"gbm": 0.5, "tabpfn": 0.5}, strict=True)


def test_blend_rows_strict_refuses_absent_column():
    import pipeline as P
    d = frame().drop(columns="tabpfn")
    with pytest.raises(ValueError, match="tabpfn"):
        P.blend_rows(d, d.kind == "forecast", {"gbm": 0.5, "tabpfn": 0.5}, strict=True)
