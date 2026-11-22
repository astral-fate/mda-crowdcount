"""Fit window multipliers to minute-level absolute error with ridge shrinkage."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from backtest_validation import predict, RECIPES, copy_scores, CHECKS

names = ["v10","v21zs","v22fm","v28_23d"]
bank = pd.read_pickle(ROOT/"data/cache/bank_v2.pkl")
b = bank[bank.kind.eq("forecast") & bank["copy"].isin(CHECKS["new without short pieces"])].copy()
for col in names:
    b[col] = predict(b, RECIPES[col])
base = names[-1]
keys = ["copy","cam","now"]
g = b.groupby(keys)
totals = g[names+["ref","y"]].sum(min_count=15)
totals = totals.loc[g.size().eq(15) & g.h.nunique().eq(15)].dropna()
scale = totals[base].clip(lower=15)
features = totals[names[:-1]+["ref"]].sub(totals[base],axis=0).div(scale,axis=0)
days = g.src_day.first().loc[totals.index]
b["previous"] = b[base]
b["absolute"] = b[base]
rowkeys = pd.MultiIndex.from_frame(b[keys])
complete = rowkeys.isin(totals.index)
for day in days.unique():
    training = days.ne(day)
    ridge = Ridge(alpha=10).fit(features[training], ((totals.y-totals[base])/scale)[training])
    train = b.loc[complete & b.src_day.ne(day)]
    X = features.reindex(pd.MultiIndex.from_frame(train[keys])).to_numpy()
    X = np.column_stack([np.ones(len(X)),X])
    pred = train[base].to_numpy()
    y = train.y.to_numpy()
    def loss(beta):
        error = pred*(1+X@beta)-y
        smooth = np.hypot(error,0.5)
        norm = pred.mean()
        return smooth.mean()/norm + .02*(beta@beta), X.T@(pred*error/smooth)/(len(y)*norm)+.04*beta
    res = minimize(loss,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
    assert res.success
    if day == "20260919_1100":
        deployment_beta = res.x.copy()
    held = complete & b.src_day.eq(day)
    Z = features.reindex(rowkeys[held]).to_numpy()
    for col, shift in [("previous",ridge.predict(pd.DataFrame(Z,columns=features.columns))),("absolute",res.x[0]+Z@res.x[1:])]:
        b.loc[held,col]=b.loc[held,base]*(1+np.clip(shift,-.15,.15))
scores=pd.DataFrame({col:copy_scores(b,b[col]) for col in ["previous","absolute"]})
scores["source_day"]=b.groupby("copy").src_day.first()
scores.to_csv(ROOT/"logs/absolute_window.csv")
print(scores.round(5));print(scores.groupby("source_day").mean().mean())

raw = pd.read_csv(ROOT/"data/raw/test.csv")
sat = raw[raw.recording.eq("20260919_1100")]
f = sat[sat.kind.eq("forecast")].drop(columns="now").rename(columns={"unit":"cam","now_minute_of_day":"now","horizon":"h"}).copy()
f["copy"]="actual"
observed = sat[sat.id.isna()].set_index(["unit","minute_of_day"]).people
def last(cam, now):
    past = observed.loc[cam].sort_index().loc[now-5:now].dropna()
    return past.iloc[-1] if len(past) else np.nan
f["ref"] = [last(cam,now) for cam,now in zip(f.cam,f.now)]
for name in names:
    f[name]=f.id.map(pd.read_csv(ROOT/f"submissions/{name}.csv").set_index("id").people)
groups=f.groupby(keys)
t=groups[names+["ref"]].sum(min_count=15)
t=t.loc[groups.size().eq(15) & groups.h.nunique().eq(15)].dropna()
z=t[names[:-1]+["ref"]].sub(t[base],axis=0).div(t[base].clip(lower=15),axis=0)
factor=pd.Series(1+np.clip(deployment_beta[0]+z.to_numpy()@deployment_beta[1:],-.15,.15),index=t.index)
ratios=factor.reindex(pd.MultiIndex.from_frame(f[keys])).to_numpy()
ok=np.isfinite(ratios)
ids=f.loc[ok,"id"]
new=f.loc[ok,base].to_numpy()*ratios[ok]
control=pd.read_csv(ROOT/"submissions/window_total_hedge_experimental.csv").set_index("id")
parent=pd.read_csv(ROOT/"logs/post_deadline_nov22/rounds/r3_combined.csv").set_index("id")
out=parent.copy()
out.loc[ids,"people"]=(new*parent.loc[ids,"people"]/control.loc[ids,"people"]).round(3)
assert out.drop(ids).equals(parent.drop(ids)) and np.isfinite(out.people).all() and out.people.ge(0).all()
out.to_csv(ROOT/"submissions/late_absolute_window.csv")
print("Eligible windows",len(t),"updated rows",(out.people!=parent.people).sum())
