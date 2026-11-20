import numpy as np
import pandas as pd
import pytest


def frame_two_copies_same_ids():
    rows = []
    for tag, off in (("C", 1.0), ("E", 3.0)):
        for k in ("forecast", "hidden", "hidden-future", "missing"):
            rows.append(pd.DataFrame({"id": ["x1", "x2"], "tag": tag, "kind": k, "truth": [10.0, 20.0],
                                      "ref": [12.0, 22.0], "pred": [10.0 + off, 20.0 + off]}))
    return pd.concat(rows, ignore_index=True)


def test_pooled_score_with_shared_ids_across_copies():
    import score_replica as S
    T = frame_two_copies_same_ids()
    s = S.score(T, "pred")
    assert s["score"] == pytest.approx((2 * 1 + 2 * 3) / (4 * 2))


def test_main_scores_copies_sharing_ids(monkeypatch, capsys):
    import score_replica as S
    monkeypatch.setattr(S, "frame", lambda name: frame_two_copies_same_ids())
    res = S.main("r11v2")
    assert res["C"]["score"] == pytest.approx(0.5) and res["E"]["score"] == pytest.approx(1.5)
    assert res["pooled"]["score"] == pytest.approx(1.0)


def test_score_rejects_missing_prediction():
    """audit 2026-11-07: rows without a prediction were silently dropped, so models were scored on different rows."""
    import score_replica as S
    T = frame_two_copies_same_ids()
    T.loc[0, "pred"] = np.nan
    with pytest.raises(ValueError, match="missing predictions"):
        S.score(T, "pred")


def test_score_partial_reports_coverage():
    import score_replica as S
    T = frame_two_copies_same_ids()
    T.loc[T.kind == "hidden", "pred"] = np.nan
    s = S.score(T, "pred", allow_partial=True)
    assert s["coverage"]["hidden"] == 0.0 and s["coverage"]["forecast"] == 1.0
