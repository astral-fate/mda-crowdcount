"""Predict hidden B/G from historical minutes with similar visible-camera counts."""
import numpy as np
import pandas as pd
from exp_same_week_transfer import ROOT, V, wide_from

bank = pd.read_pickle(ROOT / "data/cache/bank_v2.pkl")
results = []
for mask in ["A", "E", "D", "20260919_1100"]:
    raw = ROOT / "data" / ("raw" if mask.startswith("20") else f"replica/{mask}/raw")
    days = wide_from(raw/"test.csv", raw/"train.csv")
    rows = bank[bank["copy"].eq(mask) & bank.kind.eq("hidden") & bank.cam.isin(["cam_B","cam_G"])].dropna(subset=["ref","y"]).copy()
    if mask.startswith("20"):
        rows = rows[rows.hid.str.contains("cam_B",na=False)]
    day = rows.src_day.iloc[0]
    today = days[day]
    vis = today.columns.difference(["cam_B","cam_G"])
    rows["base"] = V.predict(rows,V.RECIPES["v27ms"])
    for cam,g in rows.groupby("cam"):
        donors = []
        for recording,w in days.items():
            if recording == day or cam not in w:
                continue
            part = np.log1p(w.reindex(columns=vis)).rolling(5,center=True,min_periods=1).median()
            donors.append(part.assign(target=w[cam], minute=w.index))
        donor = pd.concat(donors).dropna(subset=["target"])
        x = donor[vis].to_numpy()
        q = np.log1p(today[vis]).rolling(5,center=True,min_periods=1).median()
        predictions = []
        for minute,baseline in zip(g.tod,g.base):
            delta = x-q.loc[minute].to_numpy()
            support = np.isfinite(delta).sum(axis=1)
            distance = np.nansum(delta**2,axis=1)/np.maximum(support,1) + ((donor.minute.to_numpy()-minute)/90)**2
            eligible = np.flatnonzero(support>=3)
            best = eligible[np.argsort(distance[eligible])[:15]]
            predictions.append(donor.target.iloc[best].median() if len(best) else baseline)
        blend = .75*g.base + .25*np.array(predictions)
        for model,p in [("base",g.base),("analogs",predictions),("blend",blend)]:
            err=np.abs(g.y-p)
            results.append(dict(mask=mask,day=day,cam=cam,model=model,n=len(g),error=err.sum(),reference=np.abs(g.y-g.ref).sum()))
out=pd.DataFrame(results)
out.to_csv(ROOT/"logs/friday_visible_analogs.csv",index=False)
s=out.groupby(["day","mask","model"])[["error","reference"]].sum()
print((s.error/s.reference).unstack().round(4))
