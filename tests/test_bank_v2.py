"""Stacked validation bank v2 (plan Task 5). Runs against the built data/cache/bank_v2.pkl."""
import pandas as pd
import pytest

from conftest import ROOT

TEST = ["20260918_1100", "20260919_1100"]


@pytest.fixture(scope="module")
def b2():
    p = ROOT / "data" / "cache" / "bank_v2.pkl"
    if not p.exists():
        pytest.fail("bank_v2.pkl not built: python scripts/bank_v2.py")
    return pd.read_pickle(p)


def test_test_day_rows_match_old_bank(b2):
    old = pd.read_pickle(ROOT / "data" / "cache" / "bank.pkl")
    old = old[old.day.isin(TEST)].reset_index(drop=True)
    new = b2[b2["copy"].isin(TEST)].reset_index(drop=True)
    cols = ["day", "kind", "cam", "now", "h", "tod", "y", "ref", "gbm", "chronos", "tabpfn_v2", "tabpfn_latest"]
    pd.testing.assert_frame_equal(old[cols], new[cols])


def test_every_copy_present(b2):
    from replica_layouts import LAYOUTS
    assert set(b2["copy"]) == {l.tag for l in LAYOUTS} | set(TEST)
    assert set(b2.loc[b2["copy"].str.startswith("S"), "src_day"]) == {"short"}


def test_unique_keys(b2):
    k = ["copy", "kind", "cam", "now", "h", "tod", "hid", "round"]
    assert not b2[k].astype(str).duplicated().any()


@pytest.mark.parametrize("col", ["timesfm", "moirai", "chronos_zs", "chronos"])
def test_fm_columns_present(b2, col):
    f = b2[b2.kind == "forecast"]
    cover = f[col].notna().groupby(f["copy"]).mean()
    assert (cover > 0.95).all(), cover.to_dict()


def test_gap_filler_present(b2):
    m = b2[b2.kind == "missing"]
    cover = m.chronos_ms_ft.notna().groupby(m["copy"]).mean()
    assert (cover > 0.9).all(), cover.to_dict()
