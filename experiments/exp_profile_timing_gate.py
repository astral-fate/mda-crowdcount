"""Source-day holdouts for historical donor profiles, forecast timing, and disagreement gating."""
import re
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from exp_same_week_transfer import ROOT, V, tables, REAL_HIDDEN, wide_from

bank = pd.read_pickle(ROOT/"data/cache/bank_v2.pkl")
records = []

def report(g, cols, segment="all"):
    for name in cols:
        err = (g[name]-g.y).abs()
        assert err.notna().all()
        records.append(dict(day=g.src_day.iloc[0], mask=g["copy"].iloc[0], kind=g.kind.iloc[0],
                            segment=segment, model=name, rows=len(g), mae=err.mean(),
                            score=err.sum()/(g.ref-g.y).abs().sum()))

def hidden():
    for mask, recordings in tables().items():
        if mask == "20260919_1100":
            continue
        rows = bank[(bank["copy"]==mask)&(bank.cam=="cam_D")&bank.kind.isin(["hidden","hidden-future"])].dropna(subset=["y","ref"]).copy()
        if mask.startswith("20"):
            rows = rows[rows.hid.str.contains("cam_D",na=False)]
        day = rows.src_day.iloc[0]
        obs = recordings[day]
        profile = pd.concat([w.rolling(9,center=True,min_periods=1).median() for r,w in recordings.items() if r!=day]).groupby(level=0).median()
        rows["bank_recipe"] = V.predict(rows,V.RECIPES["v27ms"])
        for kind,g in rows.groupby("kind"):
            g=g.copy()
            hidden_cams=set(re.findall(r"cam_[A-M]",str(g.hid.unique()))) | {"cam_D"} | set(REAL_HIDDEN.get(day,[]))
            vis=obs.columns.intersection(profile.columns).difference(hidden_cams)
            ratios=((obs[vis]+1)/(profile[vis]+1)).median(axis=1).rolling(15,min_periods=1).median()
            target=g.tod if kind=="hidden" else g.now+g.h
            time=g.tod if kind=="hidden" else g.now
            g["profile"]=profile.cam_D.reindex(target).to_numpy()
            g["adjusted"]=g.profile*ratios.reindex(time).fillna(1).to_numpy()
            g["profile"]=g.profile.fillna(g.bank_recipe)
            g["adjusted"]=g.adjusted.fillna(g.bank_recipe)
            g["blend"]=.8*g.bank_recipe+.2*g.adjusted
            if kind=="hidden-future":
                from exp_g61_live_phase import blended
                raw=ROOT/"data"/("raw" if mask.startswith("20") else f"replica/{mask}/raw")
                g["G61"]=blended(raw,day,g,baseline_only=True)
                g["G61_blend"]=.8*g.G61+.2*g.adjusted
                report(g,["G61","G61_blend"])
            report(g,["bank_recipe","profile","adjusted","blend"])

def forecast():
    names=["v10","v21zs","v22fm","v28_23d"]
    base=names[-1]
    b=bank[bank.kind.eq("forecast") & bank["copy"].isin(V.CHECKS["new without short pieces"])].copy()
    for name in names:
        b[name]=V.predict(b,V.RECIPES[name])
    keys=["copy","cam","now"]
    groups=b.groupby(keys)
    totals=groups[names+["ref","y"]].sum(min_count=15)
    totals=totals.loc[groups.size().eq(15)&groups.h.nunique().eq(15)].dropna()
    f=totals[names[:-1]+["ref"]].sub(totals[base],axis=0).div(totals[base].clip(lower=15),axis=0)
    b=b.sort_values(keys+["h"]).reset_index(drop=True)
    X=f.reindex(pd.MultiIndex.from_frame(b[keys])).to_numpy()
    X=np.column_stack([np.ones(len(b)),X])
    ok=np.isfinite(X).all(axis=1)
    spread=np.ptp(np.column_stack([X[:,1:4],np.zeros(len(b))]),axis=1)
    p=b[base].to_numpy()
    y=b.y.to_numpy()
    def multiplier(train):
        x,q,t=X[train],p[train],y[train]
        def objective(beta):
            e=q*(1+x@beta)-t
            s=np.hypot(e,.5)
            return s.mean()/q.mean()+.02*(beta@beta), x.T@(q*e/s)/(len(t)*q.mean())+.04*beta
        fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        assert fit.success
        return np.nan_to_num(np.clip(X@fit.x,-.15,.15))
    b["trend"]="steady"
    b["direction"]=0
    for mask,m in b.groupby("copy"):
        path=ROOT/"data"/("raw" if mask.startswith("20") else f"replica/{mask}/raw")
        w=wide_from(path/"test.csv")[m.src_day.iloc[0]]
        for (cam,now),g in m.groupby(["cam","now"]):
            hist=w[cam].loc[now-9:now]
            early=hist.loc[now-9:now-5].mean()
            late=hist.loc[now-4:now].mean()
            trend=(late-early)/max(early,1)
            direction=int(trend>.05)-int(trend<-.05)
            b.loc[g.index,["trend","direction"]]=[["falling","steady","rising"][direction+1],direction]
    def shifted(values,sign):
        out=values.copy()
        for _,g in b[ok].groupby(keys):
            ix=g.index.to_numpy()
            out[ix]=np.interp(g.h+sign*g.direction,g.h,values[ix])
        return out
    days=b.src_day.to_numpy()
    for day in np.unique(days):
        train=(days!=day)&ok
        held=days==day
        correction=multiplier(train)
        absolute=p*(1+correction)
        # Select shift polarity and high-disagreement weight on inner held-out days.
        losses=np.zeros((2,3))
        for inner in np.unique(days[train]):
            it=train&(days!=inner)
            val=train&(days==inner)
            adj=multiplier(it)
            a=p*(1+adj)
            high=spread>np.median(spread[it])
            for j,(shift,weight) in enumerate(zip([0,-1,1],[1,.5,0])):
                losses[0,j]+=np.abs(shifted(a,shift)[val]-y[val]).mean()
                gated=p*(1+adj*np.where(high,weight,1))
                losses[1,j]+=np.abs(gated[val]-y[val]).mean()
        shift=[0,-1,1][losses[0].argmin()]
        weight=[1,.5,0][losses[1].argmin()]
        high=spread>np.median(spread[train])
        for name,arr in dict(absolute=absolute,timing=shifted(absolute,shift),gate=p*(1+correction*np.where(high,weight,1))).items():
            b.loc[held,name]=arr[held]
    cols=["absolute","timing","gate"]
    for _,g in b.dropna(subset=["y","ref"]).groupby("copy"):
        report(g,cols)
        for seg,s in g.groupby("trend"):
            report(s,cols,seg)

hidden()
forecast()
results=pd.DataFrame(records)
results.to_csv(ROOT/"logs/profile_timing_gate.csv",index=False)
print(results.query("segment=='all'").groupby(["kind","model","day"])[["score","mae"]].mean().groupby(["kind","model"]).mean())
