"""Backtest of the public recipes on a validation bank (plan Task 5)."""
import numpy as np
import pandas as pd
import pytest


def toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for copy, src in (("A", "s1"), ("C", "s1"), ("B", "s2")):
        for k in ("forecast", "hidden", "hidden-future", "missing"):
            y = rng.uniform(10, 100, n)
            rows.append(pd.DataFrame({"copy": copy, "src_day": src, "kind": k, "y": y,
                                      "ref": y + rng.normal(0, 10, n), "gbm": y + rng.normal(0, 5, n)}))
    return pd.concat(rows, ignore_index=True)


def test_perfect_prediction_scores_zero():
    import backtest_validation as V
    b = toy()
    assert (V.copy_scores(b, b.y.values) == 0).all()


def test_reference_scores_one():
    import backtest_validation as V
    b = toy()
    assert np.allclose(V.copy_scores(b, b.ref.values), 1.0)


def test_recipe_renormalises_missing_column():
    import backtest_validation as V
    g = pd.DataFrame({"gbm": [10.0, 20.0], "tirex": [np.nan, 40.0], "timesfm": [30.0, 30.0]})
    p = V.predict(g.assign(kind="hidden"), {"hidden": {"gbm": 0.5, "tirex": 0.25, "timesfm": 0.25}})
    assert p[0] == pytest.approx((0.5 * 10 + 0.25 * 30) / 0.75)
    assert p[1] == pytest.approx(0.5 * 20 + 0.25 * 40 + 0.25 * 30)


def test_fm_slot_is_row_mean_of_its_models():
    import backtest_validation as V
    g = pd.DataFrame({"kind": "forecast", "gbm": [0.0], "chronos": [10.0], "timesfm": [30.0], "moirai": [np.nan]})
    p = V.predict(g, {"forecast": {"gbm": 0.5, ("chronos", "timesfm", "moirai"): 0.5}})
    assert p[0] == pytest.approx(0.5 * 0 + 0.5 * 20)


def test_pooled_weights_source_days_equally():
    import backtest_validation as V
    s = pd.Series({"A": 1.0, "C": 1.0, "E": 1.0, "B": 0.0})
    src = {"A": "s1", "C": "s1", "E": "s1", "B": "s2"}
    assert V.pooled(s, src) == pytest.approx(0.5)


def test_agreement_counts_pairs():
    import backtest_validation as V
    good = pd.Series(V.PUBLIC)
    a = V.agreement(good)
    assert a["pairs_right"] == a["pairs_total"] >= 5 and a["spearman"] == pytest.approx(1.0)
    flipped = -good
    assert V.agreement(flipped)["pairs_right"] == 0


def test_every_check_scored_on_the_same_recipes():
    """review finding: old checks kept v21hx, new ones dropped it, which made the comparison unfair."""
    import backtest_validation as V
    _, E, Sm, _ = V.main()
    sets = E.groupby("check").recipe.apply(frozenset)
    assert sets.nunique() == 1


def test_copy_scores_rejects_missing_prediction():
    """audit 2026-11-07: a NaN prediction used to drop its error but keep its reference error (score improved)."""
    import backtest_validation as V
    b = toy()
    p = b.ref.values.copy()
    p[3] = np.nan
    with pytest.raises(ValueError, match="missing predictions"):
        V.copy_scores(b, p)


def test_copy_scores_excludes_rows_without_truth_or_reference_for_every_candidate():
    import backtest_validation as V
    b = toy()
    b.loc[5, "y"] = np.nan
    b.loc[6, "ref"] = np.nan
    p = b.ref.values.copy()
    p[5] = np.nan                      # unlabeled row: a missing prediction there is fine
    s = V.copy_scores(b, p)
    assert np.allclose(s, 1.0)
