"""Per-copy fine-tuned Chronos forecaster + gap filler (plan Task 3)."""
import numpy as np


def test_folds_group_tags_by_source():
    import replica_v2_models as R
    f = R.folds(["C", "E", "D", "S3"])
    assert f == {"20260911_1100": ["C", "E"], "20260912_1100": ["D"], "20260905_1124": ["S3"]}


def test_source_never_in_training():
    import replica_v2_models as R
    for tag in ("C", "D", "S1"):
        src = R.BY_TAG[tag].source
        W_tr = R.train_frames(tag)
        assert src not in W_tr and len(W_tr) >= 5


def test_split_pred_routes_keys_to_tags():
    import replica_v2_models as R
    a, b = np.arange(15.0), np.ones(15)
    pred = {"20260911_1100": {"ft": {("test", "20260911_1100", 700, "cam_A", "C"): a,
                                     ("test", "20260911_1100", 700, "cam_A", "E"): b},
                              "zero": {("test", "20260911_1100", 700, "cam_A", "C"): b}}}
    out = R.split_pred(pred)
    assert set(out) == {"C", "E"}
    assert np.array_equal(out["C"]["20260911_1100"]["ft"][("test", "20260911_1100", 700, "cam_A")], a)
    assert np.array_equal(out["E"]["20260911_1100"]["ft"][("test", "20260911_1100", 700, "cam_A")], b)
    assert out["E"]["20260911_1100"]["zero"] == {}


def test_split_pred_ignores_run_metadata():
    """real chronos_ft outputs also carry 'secs' (float) and 'cfg' (dict of settings) next to the predictions."""
    import replica_v2_models as R
    a = np.arange(15.0)
    pred = {"20260911_1100": {"ft": {("test", "20260911_1100", 700, "cam_A", "C"): a},
                              "zero": {("test", "20260911_1100", 700, "cam_A", "C"): a},
                              "secs": 169.8, "cfg": {"lr": 1e-5, "steps": 2000}}}
    out = R.split_pred(pred)
    assert set(out) == {"C"} and set(out["C"]["20260911_1100"]) == {"ft", "zero"}
