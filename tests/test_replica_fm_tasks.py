"""Zero-shot FM task export for the replica copies (plan Task 4)."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def tasks():
    import replica_fm_tasks as F
    return F.export(["E", "S3"])


def test_one_task_per_forecast_group(tasks):
    for tag in ("E", "S3"):
        tr = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "truth.csv")
        f = tr[tr.kind == "forecast"]
        want = {(int(n), c) for n, c in zip(f.now_minute_of_day, f.unit)}
        got = {(int(k[2]), k[3]) for k, _ in tasks[tag]}
        assert want <= got
        assert all(k[0] == "eval" and k[1] == tag for k, _ in tasks[tag])


def test_history_stops_at_now(tasks):
    te = pd.read_csv(ROOT / "data" / "replica" / "E" / "raw" / "test.csv")
    rel = te[te.id.isna()].pivot_table(index="minute_of_day", columns="unit", values="people")
    for (part, tag, now, cam), y in tasks["E"][:200]:
        y = np.asarray(y, float)
        assert len(y) <= 360
        v = rel[cam].get(int(now), np.nan)
        if not np.isnan(v):
            assert y[-1] == pytest.approx(v)
