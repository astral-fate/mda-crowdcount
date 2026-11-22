"""Replay production window scaling against the released A-F forecast request IDs."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from exp_prayer_transition import ROOT, BLEND, COPIES, predict, copy_scores

bank = pd.read_pickle(ROOT / "data/cache/bank_v2.pkl")
bank = bank[bank.kind.eq("forecast") & bank["copy"].isin(COPIES)].copy()
keys = ["copy", "cam", "now"]
members = ["gbm", "chronos", "timesfm", "moirai", "chronos_zs", "tabpfn_v2", "ref"]
bank["base"] = predict(bank, BLEND)
groups = bank.groupby(keys)
totals = groups[members + ["base", "y"]].sum(min_count=15)
totals = totals.loc[groups.size().eq(15) & groups.h.nunique().eq(15)].dropna()
days = groups.src_day.first().reindex(totals.index)
out = []
for tag in "ABCDEF":
    raw = pd.read_csv(ROOT / f"data/replica/{tag}/raw/test.csv")
    requests = raw.loc[raw.kind.eq("forecast"), ["unit","now_minute_of_day","horizon"]].rename(
        columns={"unit":"cam","now_minute_of_day":"now","horizon":"h"}).assign(copy=tag)
    arm = bank[bank["copy"].eq(tag)]
    fold = requests.merge(arm[keys + ["h","base"] + members], on=keys+["h"], how="left", validate="one_to_one")
    windows = fold.groupby(keys)
    assert windows.h.apply(lambda h: set(h) == set(range(1,16))).all()
    values = windows[members + ["base"]].sum(min_count=15).dropna()
    day = arm.src_day.unique().item()
    train = totals.loc[days.ne(day)]
    def features(table):
        return table[members].sub(table.base, axis=0).div(table.base.clip(lower=15),axis=0)
    model = Ridge(alpha=10).fit(features(train),(train.y-train.base)/train.base.clip(lower=15))
    factors = pd.Series(1+np.clip(model.predict(features(values)),-.15,.15),index=values.index)
    fold["candidate"] = fold.base * factors.reindex(pd.MultiIndex.from_frame(fold[keys])).fillna(1).to_numpy()
    # Join labels only after inference.
    scored = fold.merge(arm[keys+["h","y","kind"]],on=keys+["h"],validate="one_to_one")
    assert len(scored)==len(fold) and scored.base.notna().all()
    a,b = [copy_scores(scored,scored[c]).iloc[0] for c in ("base","candidate")]
    out.append((tag,day,len(values),windows.ngroups,len(scored),a,b,b-a))
r=pd.DataFrame(out,columns=["copy","day","complete","requested","rows","baseline","candidate","delta"])
print(r.to_string(index=False));print(r.groupby("day")[["baseline","candidate","delta"]].mean())
r.to_csv(ROOT/"logs/window_total_blind.csv",index=False)
