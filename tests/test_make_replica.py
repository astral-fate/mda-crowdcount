"""Generalised replica builder (validation bank v2, plan Task 2)."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

REAL = ROOT / "data" / "replica"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import make_replica as M
    from replica_layouts import BY_TAG
    root = tmp_path_factory.mktemp("rep")
    out = {}
    for t in ("A", "B", "C", "D", "E", "S1", "S3"):
        out[t] = M.build(BY_TAG[t], root=root)
    return out


def load(raw):
    return {n: pd.read_csv(raw / f"{n}.csv") for n in ("test", "train", "truth")}


def nows(raw):
    tr = pd.read_csv(raw / "truth.csv")
    return set(tr[tr.kind == "forecast"].now_minute_of_day.astype(int))


@pytest.mark.parametrize("tag", ["A", "B"])
def test_a_b_reproduce_existing(built, tag):
    for n in ("test", "train", "truth", "recordings"):
        assert (built[tag] / f"{n}.csv").read_bytes() == (REAL / tag / "raw" / f"{n}.csv").read_bytes(), n


@pytest.mark.parametrize("tag", ["C", "D", "E", "S1"])
def test_no_leak(built, tag):
    from replica_layouts import BY_TAG
    d = load(built[tag])
    holes = d["test"][d["test"].id.notna()]
    assert set(d["truth"].id) <= set(holes.id)
    assert holes.people.isna().all()
    assert not (d["train"].recording == BY_TAG[tag].source).any()


def test_hidden_never_released(built):
    te = load(built["C"])["test"]
    assert te[te.unit == "cam_D"].id.notna().all()
    assert (te.unit == "cam_D").any()


def test_blank_after_now(built):
    te = load(built["E"])["test"]
    rel = te[te.id.isna()].minute_of_day.values
    for n in nows(built["E"]):
        assert not ((rel > n) & (rel <= n + 30)).any(), n


def test_shift(built):
    a = nows(built["A"])
    assert nows(built["E"]) == {n + 15 for n in a if n + 45 <= 1274}


def test_shift_drops_out_of_range(tmp_path):
    import make_replica as M
    from replica_layouts import Layout
    raw = M.build(Layout("X", "20260911_1100", "20260918_1100", ("cam_B",), shift=240), root=tmp_path)
    ns = nows(raw)
    assert ns and max(ns) + 30 <= 1274


def test_short_piece_nows_fit(built):
    ns = nows(built["S3"])
    assert len(ns) >= 1 and all(n + 30 <= 817 for n in ns)


def test_hidden_absent_camera_skipped(tmp_path, capsys):
    import make_replica as M
    from replica_layouts import Layout
    raw = M.build(Layout("X", "20260911_1100", "20260918_1100", ("cam_K",)), root=tmp_path)
    tr = pd.read_csv(raw / "truth.csv")
    assert not tr.kind.isin(["hidden", "hidden-future"]).any()
    assert "skip hidden cam_K: not recorded on 20260911_1100" in capsys.readouterr().out


@pytest.mark.parametrize("tag", ["A", "C", "D", "E", "S1", "S3"])
def test_ids_unique(built, tag):
    assert load(built[tag])["truth"].id.is_unique
