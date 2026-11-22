"""Window-level ridge on reproducible saved recipe outputs; compare to G78b."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from backtest_validation import predict, RECIPES, copy_scores, CHECKS

names = ["v10","v21zs","v22fm","v28_23d"]
base = names[-1]
keys = ["copy","cam","now"]
bank = pd.read_pickle(ROOT/"data/cache/bank_v2.pkl")
bank = bank[bank.kind.eq("forecast") & bank["copy"].isin(CHECKS["new without short pieces"])].copy()
for name in names:
    bank[name] = predict(bank, RECIPES[name])
def totals(frame):
    groups = frame.groupby(keys)
    cols = names + ["ref"] + (["y"] if "y" in frame else [])
    return groups[cols].sum(min_count=15).loc[groups.size().eq(15) & groups.h.nunique().eq(15)].dropna()
def features(t):
    return t[names[:-1]+["ref"]].sub(t[base],axis=0).div(t[base].clip(lower=15),axis=0)
def corrected(train, frame):
    fit = totals(train)
    model = Ridge(alpha=10).fit(features(fit), (fit.y-fit[base])/fit[base].clip(lower=15))
    windows = totals(frame.drop(columns="y",errors="ignore"))
    factor = pd.Series(1+np.clip(model.predict(features(windows)),-.15,.15),index=windows.index)
    return frame[base]*factor.reindex(pd.MultiIndex.from_frame(frame[keys])).fillna(1).to_numpy()
bank["candidate"] = np.nan
for day, held in bank.groupby("src_day"):
    bank.loc[held.index,"candidate"] = corrected(bank[bank.src_day.ne(day)],held)
scores = pd.DataFrame({k:copy_scores(bank,bank[k]) for k in [base,"candidate"]})
print(scores,scores.mean())
scores.to_csv(ROOT/"logs/window_hedge_replay.csv")

raw = pd.read_csv(ROOT/"data/raw/test.csv")
sat = raw[raw.recording.eq("20260919_1100")]
frame = sat[sat.kind.eq("forecast")].drop(columns="now").rename(columns={"unit":"cam","now_minute_of_day":"now","horizon":"h"}).copy()
frame["copy"]="actual"
released = sat[sat.id.isna()].set_index(["unit","minute_of_day"]).people
frame["ref"]=[released.get((cam,t), np.nan) for cam,t in zip(frame.cam,frame.now)]
for idx in frame.index[frame.ref.isna()]:
    row=frame.loc[idx]; history=released.loc[row.cam].sort_index().loc[row["now"]-5:row["now"]].dropna()
    if len(history): frame.at[idx,"ref"]=history.iloc[-1]
for name in names:
    frame[name]=frame.id.map(pd.read_csv(ROOT/f"submissions/{name}.csv").set_index("id").people)
assert frame[names].notna().all().all()
# Freeze training to other source days to exclude Sep 19 rehearsal labels.
frame["candidate"]=corrected(bank[bank.src_day.ne("20260919_1100")],frame)
parent=pd.read_csv(ROOT/"final_sub/v71hedge.csv").set_index("id")
out=parent.copy()
complete=pd.MultiIndex.from_frame(frame[keys]).isin(totals(frame).index)
ids=frame.loc[complete,"id"]
out.loc[ids,"people"]=frame.loc[complete,"candidate"].round(3).to_numpy()
assert out.index.is_unique and np.isfinite(out.people).all() and (out.people>=0).all()
assert out.drop(ids).equals(parent.drop(ids))
print("complete windows",len(totals(frame)),"changed rows",(out.people != parent.people).sum())
out.to_csv(ROOT/"submissions/window_total_hedge_experimental.csv")
