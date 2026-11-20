"""v40all must equal the separately built candidates it stacks (scripts/build_v40all.py vs scripts/rebuild_finals.py)."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

SUB = ROOT / "submissions"


def load(name, idx):
    return pd.read_csv(SUB / f"{name}.csv").set_index("id").people.reindex(idx)


@pytest.fixture(scope="module")
def built():
    import build_v40all as B
    h, p, log = B.build()
    return h, p.clip(lower=0).round(3), log


def test_no_component_touches_undeclared_rows(built):
    _, _, log = built
    assert all(c["stray_rows"] == 0 for c in log), [c["component"] for c in log if c["stray_rows"]]


def test_matches_v39plsat_outside_friday_hidden_g(built):
    h, p, _ = built
    g = (h.recording == "20260918_1100") & (h.kind == "hidden") & (h.unit == "cam_G")
    other = load("v39plsat", h.index)
    assert np.abs(p[~g] - other[~g]).max() <= 5e-4


def test_friday_hidden_g_matches_v38gpool(built):
    h, p, _ = built
    g = (h.recording == "20260918_1100") & (h.kind == "hidden") & (h.unit == "cam_G")
    assert np.abs(p[g] - load("v38gpool", h.index)[g]).max() <= 5e-4
