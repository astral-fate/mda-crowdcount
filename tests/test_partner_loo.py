"""G33 partner single-minute surprise for missing holes (features.missing_rows p_loo)."""
import numpy as np
import pandas as pd


def table():
    idx = np.arange(600, 640)
    rng = np.random.default_rng(0)
    W = pd.DataFrame({"cam_A": rng.uniform(20, 40, 40), "cam_E": rng.uniform(20, 40, 40),
                      "cam_C": rng.uniform(20, 40, 40)}, index=idx)
    return W


def test_p_loo_is_partner_minute_surprise():
    import features as F
    W = table()
    Wb = W.copy(); Wb.loc[610:614, "cam_A"] = np.nan
    d = F.missing_rows(Wb, [("cam_A", 610, 614)], pd.Series(dtype=float), "Fri", truth=W)
    L = np.log1p(W["cam_E"])
    want = L[612] - 0.5 * (L[611] + L[613])
    assert np.isclose(d.set_index("minute_of_day").p_loo[612], want)


def test_p_loo_nan_without_partner_or_when_partner_blank():
    import features as F
    W = table()
    Wb = W.copy(); Wb.loc[610:614, "cam_C"] = np.nan                     # cam_C has no partner
    assert F.missing_rows(Wb, [("cam_C", 610, 614)], pd.Series(dtype=float), "Fri", truth=W).p_loo.isna().all()
    Wb = W.copy(); Wb.loc[610:614, "cam_A"] = np.nan; Wb.loc[611, "cam_E"] = np.nan
    d = F.missing_rows(Wb, [("cam_A", 610, 614)], pd.Series(dtype=float), "Fri", truth=W).set_index("minute_of_day")
    assert np.isnan(d.p_loo[612]) and np.isnan(d.p_loo[611]) and np.isnan(d.p_loo[610])
    assert not np.isnan(d.p_loo[613])


def test_v3_feature_list():
    import features as F
    assert F.MS_FEATS_V3 == F.MS_FEATS_V2 + ["p_loo"]
