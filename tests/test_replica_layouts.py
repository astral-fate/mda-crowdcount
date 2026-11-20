import pandas as pd

from conftest import ROOT


def test_tags_unique():
    from replica_layouts import LAYOUTS
    assert len({l.tag for l in LAYOUTS}) == len(LAYOUTS)


def test_a_b_match_existing_pairs():
    import make_replica as M
    from replica_layouts import LAYOUTS
    by = {l.tag: l for l in LAYOUTS}
    for t in ("A", "B"):
        src, like = M.PAIRS[t]
        assert (by[t].source, by[t].like) == (src, like)
        assert list(by[t].hidden) == M.HIDDEN[like]
        assert by[t].shift == 0 and not by[t].short


def test_every_source_is_a_train_recording():
    from replica_layouts import LAYOUTS
    rec = pd.read_csv(ROOT / "data" / "raw" / "recordings.csv").set_index("recording")
    assert all(rec.at[l.source, "split"] == "train" for l in LAYOUTS)
