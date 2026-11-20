"""Change model for hidden-future (v30cf): rule compliance and shape."""
import numpy as np
import pandas as pd
import pytest

REC = "20260911_1100"


@pytest.fixture(scope="module")
def data():
    import change_model as C
    return C.load_released()


def test_features_use_no_row_after_now(data):
    """competition rule: a forecast / hidden-future hole may use no row after its `now`."""
    import change_model as C
    Ws, rec = data
    W = Ws[REC]
    now = 900
    a = C.frame(W, REC, rec).set_index(["now", "cam"]).loc[now]
    W2 = W.copy()
    W2.loc[W2.index > now, :] = W2.loc[W2.index > now, :] * 3 + 50   # change every row after now
    b = C.frame(W2, REC, rec).set_index(["now", "cam"]).loc[now]
    feats = C.CTX + C.OWN + ["last"]
    pd.testing.assert_frame_equal(a[feats], b[feats])


def test_hidden_cameras_are_not_sources_and_still_get_rows(data):
    import change_model as C
    Ws, rec = data
    W = Ws[REC].drop(columns=["cam_B"])          # as on the real test day: the hidden camera has no released rows
    f = C.frame(W, REC, rec, hidden=["cam_B", "cam_G"])
    assert (f.cam == "cam_B").any()               # the hidden camera still gets a row per minute (it is predicted)
    assert f[["cam_B_5", "cam_B_10", "cam_G_5", "cam_G_10"]].isna().all().all()


def test_ramp_mean_over_horizons_equals_change():
    import change_model as C
    h = np.arange(1, 16)
    out = C.ramp(np.full(15, 100.0), np.full(15, 0.2), h)
    assert np.log1p(out).mean() - np.log1p(100.0) == pytest.approx(0.2, abs=1e-9)
