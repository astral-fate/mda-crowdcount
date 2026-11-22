"""Select a camera and 1-15 minute lead on other days; score held-out correlations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load, wide
from prayer import prayer_features

train, test, recordings = load()
observed = wide(pd.concat([train, test[test.id.isna()]]), recordings)
signals = {}
cams = [f"cam_{c}" for c in "ABCDEFGH"]
for rec, w in observed.items():
    if "cam_D" not in w:
        continue
    day = pd.Timestamp(rec[:8])
    phase = prayer_features(day.date().isoformat(), w.index, day.strftime("%a"))
    # Model the mean temporal change by nearest prayer and ten-minute phase.
    changes = np.log1p(w.reindex(columns=cams)).diff()
    changes["phase"] = (phase.pr_id * 1000 + np.floor(phase.pr_near / 10)).to_numpy()
    signals[rec] = changes

out = []
for day in sorted({rec[:8] for rec in signals}):
    training = [v for rec, v in signals.items() if rec[:8] != day]
    typical = pd.concat(training).groupby("phase")[cams].mean()
    records = []
    for rec, v in signals.items():
        residual = v[cams] - typical.reindex(v.phase).fillna(0).set_axis(v.index)
        for cam in cams:
            if cam == "cam_D":
                continue
            for lag in range(1, 16):
                pair = pd.concat([residual[cam].shift(lag), residual.cam_D], axis=1).dropna()
                if len(pair) >= 30:
                    records.append((rec[:8], cam, lag, len(pair), pair.iloc[:, 0].corr(pair.iloc[:, 1])))
    table = pd.DataFrame(records, columns=["day","camera","lag","n","r"])
    daily = table.groupby(["day","camera","lag"]).r.mean().unstack("day")
    eligible = daily.drop(columns=day).dropna()
    visible = {cam for rec, v in signals.items() if rec[:8] == day for cam in cams if v[cam].notna().any()}
    eligible = eligible[eligible.index.get_level_values("camera").isin(visible)]
    cam, lag = eligible.mean(axis=1).idxmax()
    out.append(dict(day=day, camera=cam, lead_minutes=lag,
                    train_r=eligible.loc[(cam, lag)].mean(), held_r=daily.at[(cam, lag),day],
                    pairs=table.query("day == @day and camera == @cam and lag == @lag").n.sum()))
result = pd.DataFrame(out)
print(result.to_string(index=False))
result.to_csv(ROOT / "logs/camera_lead.csv", index=False)
