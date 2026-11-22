"""Fit one ridge correction per complete 15-minute forecast window. Hold out source days."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from exp_prayer_transition import ROOT, BLEND, COPIES, predict, copy_scores

bank = pd.read_pickle(ROOT / "data/cache/bank_v2.pkl")
rows = bank.loc[bank.kind.eq("forecast") & bank["copy"].isin(COPIES)].dropna(subset=["y", "ref"]).copy()
rows["baseline"] = predict(rows, BLEND)
keys = ["copy", "cam", "now"]
members = ["gbm", "chronos", "timesfm", "moirai", "chronos_zs", "tabpfn_v2", "ref"]
windows = rows.groupby(keys)
totals = windows[members + ["baseline", "y"]].sum(min_count=15)
eligible = windows.h.nunique().eq(15) & windows.size().eq(15) & totals.notna().all(axis=1)
totals = totals.loc[eligible]
scale = totals.baseline.clip(lower=15)
features = totals[members].sub(totals.baseline, axis=0).div(scale, axis=0)
target = (totals.y - totals.baseline) / scale
days = windows.src_day.first().loc[totals.index]
ratio = pd.Series(1., index=totals.index)
for day in days.unique():
    train = days.ne(day)
    model = Ridge(alpha=10).fit(features[train], target[train])
    ratio.loc[~train] += np.clip(model.predict(features[~train]), -.15, .15)
rows["candidate"] = rows.baseline * ratio.reindex(pd.MultiIndex.from_frame(rows[keys])).fillna(1).to_numpy()
scores = pd.DataFrame({c:copy_scores(rows, rows[c]) for c in ["baseline","candidate"]})
scores["delta"] = scores.candidate - scores.baseline
scores["source_day"] = rows.groupby("copy").src_day.first()
scores.to_csv(ROOT / "logs/window_total_rescale.csv")
print(len(totals), "eligible windows of",len(eligible))
print(scores.round(5))
print(scores.groupby("source_day").mean().mean())
