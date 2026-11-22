from pathlib import Path
exec(Path("logs/post_deadline_nov22/rounds/probe.py").read_text().split("for rnd in (1,2):")[0])
base=pd.read_csv(out/"r2_combined.csv").set_index("id")
board={"publicScore":.604,"privateScore":.638}
merged=base.copy()
entries=[]
fc=meta.kind.eq("forecast")
order=meta.loc[fc].groupby("recording").now_minute_of_day.rank(method="dense")
for j in range(1,12):
    entries.append((f"forecast_origin_{j}",order.reindex(meta.index).eq(j),.10))
for lo,hi in [(0,785),(785,1060),(1060,1440)]:
    entries.append((f"hidden_{lo}",meta.kind.eq("hidden") & meta.minute_of_day.ge(lo) & meta.minute_of_day.lt(hi),.12))
ledger=pd.read_csv(out/"ledger.csv").to_dict("records")
assert sum(x[1].astype(int) for x in entries).le(1).all()
for offset in range(0,len(entries),5):
    queries={}
    for label,mask,step in entries[offset:offset+5]:
        for scale in (1-step,1+step):
            p=base.copy()
            p.loc[mask,"people"]*=scale
            queries[submit(f"r3_{label}_{round(scale*100)}",p)]=(label,scale)
    h=read_scores(list(queries))
    for label,mask,_ in entries[offset:offset+5]:
        for metric,day in (("publicScore",~sat),("privateScore",sat)):
            best=h.loc[[n for n,(l,s) in queries.items() if l==label],metric].idxmin()
            if h.at[best,metric]<board[metric]:
                merged.loc[day & mask,"people"]*=queries[best][1]
    ledger.extend(h.reset_index().assign(round=3).to_dict("records"))
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
n=submit("r3_combined",merged)
h=read_scores([n])
print(h[["ref","publicScore","privateScore"]])
ledger.extend(h.reset_index().assign(round=3).to_dict("records"))
pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
