"""Frozen historical slot median with contemporaneous donor scaling on PeMS04 flow."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

raw = np.load(sys.argv[1])["data"][:, :8, 0].reshape(-1, 288, 8)
profile = np.median(raw[:-7],axis=0)
rows = []
for day, observed in enumerate(raw[-7:]):
    for target in range(8):
        donors = np.arange(8) != target
        for origin in range(12, 280, 12):
            future = np.arange(origin+1,origin+4)
            for mask in ["gap","forecast","hidden","hidden_future"]:
                # Gap and hidden reconstruction allow concurrent donor observations.
                available = future if mask in ["gap","hidden"] else np.repeat(origin,3)
                ratio = np.median((observed[available][:,donors]+1)/(profile[available][:,donors]+1),axis=1)
                baseline = profile[future,target]
                if mask == "gap":
                    baseline = np.linspace(observed[origin,target],observed[origin+4,target],5)[1:-1]
                if mask == "forecast":
                    baseline = np.repeat(observed[origin,target],3)
                prediction = .5*baseline + .5*profile[future,target]*ratio
                y = observed[future,target]
                rows.append((day,target,mask,np.abs(y-baseline).mean(),np.abs(y-prediction).mean()))
scores = pd.DataFrame(rows,columns=["day","sensor","mask","baseline_mae","blend_mae"])
result = scores.groupby(["day","mask"])[["baseline_mae","blend_mae"]].mean()
result.to_csv(Path(__file__).resolve().parents[1]/"logs/external_sensor_masks.csv")
print(result.groupby("mask").mean())
