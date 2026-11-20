"""Perturbation invariance (TrafficFlowBench audit technique, 2026-11-07): for every REAL forecast origin, scrambling
every released row after `now` on all cameras must leave the model inputs bit-identical. Covers the GBM / TabPFN
feature rows (features.forecast_rows on the production masking) and the Chronos context (chronos_tasks.task)."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT


def real_day(rec_id):
    import train as T
    from common import wide
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv")
    W = wide(te[te.id.isna()], rec)[rec_id]
    T.weekday_of(rec, rec_id)
    nows = sorted(te[(te.kind == "forecast") & (te.recording == rec_id)].now_minute_of_day.unique())
    return W, rec, [int(n) for n in nows]


def scramble_after(W, now, seed):
    rng = np.random.default_rng(seed)
    V = W.copy()
    late = V.index > now
    V.loc[late, :] = rng.uniform(0, 500, size=(int(late.sum()), V.shape[1]))
    return V


@pytest.mark.parametrize("rec_id", ["20260918_1100", "20260919_1100"])
def test_forecast_features_ignore_rows_after_now(rec_id):
    from common import plaza_profile, wide
    from features import FC_FEATS, forecast_rows
    tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    W, rec, nows = real_day(rec_id)
    prof = plaza_profile(wide(tr, rec))
    for k, now in enumerate(nows):
        a = forecast_rows(W, [now], list(W.columns), prof, rec_id, with_target=False)
        b = forecast_rows(scramble_after(W, now, k), [now], list(W.columns), prof, rec_id, with_target=False)
        assert len(a) == len(b) > 0
        pd.testing.assert_frame_equal(a[FC_FEATS + ["ref"]].reset_index(drop=True),
                                      b[FC_FEATS + ["ref"]].reset_index(drop=True))


@pytest.mark.parametrize("rec_id", ["20260918_1100", "20260919_1100"])
def test_chronos_context_ignores_rows_after_now(rec_id):
    from chronos_tasks import task
    W, rec, nows = real_day(rec_id)
    for k, now in enumerate(nows):
        a, b = task(W, rec_id, now, rec), task(scramble_after(W, now, k), rec_id, now, rec)
        np.testing.assert_array_equal(a["target"], b["target"])
        for c in a["past_covariates"]:
            np.testing.assert_array_equal(a["past_covariates"][c], b["past_covariates"][c])


def test_scramble_is_detected_when_rows_leak():
    """guard: the check must FAIL if a feature reads a row after now (here: the minute right after now)."""
    W, rec, nows = real_day("20260918_1100")
    now = nows[3]
    nxt = W.index[W.index > now][0]
    assert W.loc[nxt].fillna(-1).ne(scramble_after(W, now, 0).loc[nxt].fillna(-1)).any()
