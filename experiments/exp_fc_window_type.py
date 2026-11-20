"""Window-type split (idea from TrafficFlowBench: scored origins were selected by post-origin behaviour).
Label each origin by what follows: change = log(median of the first 5 released minutes after now+15 ... now+35)
- log(level at now). Real origins: from released rows after the 30-min blank (analysis only, never a feature).
Bank origins: from the bank truth y at h = 11..15 vs level at now. Types: rise (> +0.15), fall (< -0.15), flat.
Then: type mix real vs bank, and recipe ranking per type (bank), reweighted to the real mix.
  python experiments/exp_fc_window_type.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from exp_fc_origin_gap import REP, released  # noqa: E402

TH = 0.15


def typ(c):
    return "rise" if c > TH else ("fall" if c < -TH else "flat")


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    real = []
    for rec, g in te[te.kind == "forecast"].groupby("recording"):
        rel = released(ROOT / "data" / "raw" / "test.csv", rec)
        for (cam, now), _ in g.groupby(["unit", "now_minute_of_day"]):
            s = rel[cam]
            lvl = s[(s.index <= now)].iloc[-3:].median()
            after = s[(s.index > now + 15) & (s.index <= now + 45)].iloc[:5]
            if len(after) < 3 or lvl < 5:
                continue
            real.append(dict(day=rec, cam=cam, now=now, change=np.log1p(after.median()) - np.log1p(lvl)))
    R = pd.DataFrame(real); R["type"] = R.change.map(typ)
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    f = b[(b.kind == "forecast") & ~b["copy"].str.startswith("S")].copy()
    key = ["copy", "cam", "now"]
    late = f[f.h >= 11].groupby(key).y.median()
    lvl = f.groupby(key).ref.first()
    ch = (np.log1p(late) - np.log1p(lvl)).rename("change")
    f = f.merge(ch.reset_index(), on=key)
    f = f[f.ref >= 5].reset_index(drop=True)
    f["type"] = f.change.map(typ)
    zs3 = f[["chronos_zs", "timesfm", "moirai"]].mean(axis=1)
    rec = {"v22fm": .10 * f.gbm + .125 * f.chronos + .375 * zs3 + .40 * f.tabpfn_v2,
           "v10": .10 * f.gbm + .50 * f.chronos + .40 * f.tabpfn_v2, "tab": .10 * f.gbm + .20 * f.chronos + .70 * f.tabpfn_v2,
           "zs3": zs3, "tabpfn": f.tabpfn_v2, "ftchr": f.chronos, "gbm": f.gbm}
    print("TYPE MIX (share of origins)")
    print("  real Fri:", R[R.day == "20260918_1100"].type.value_counts(normalize=True).round(2).to_dict(),
          "| real Sat:", R[R.day == "20260919_1100"].type.value_counts(normalize=True).round(2).to_dict())
    o = f.drop_duplicates(key)
    print("  bank    :", o.type.value_counts(normalize=True).round(2).to_dict(),
          "| bank test-day folds:", o[o["copy"].str.startswith("2026")].type.value_counts(normalize=True).round(2).to_dict())
    rows = []
    for t, g in f.groupby("type"):
        r = (g.ref - g.y).abs().sum()
        rows.append(dict(type=t, n=len(g), **{k: round(float((p[g.index] - g.y).abs().sum() / r), 3) for k, p in rec.items()},
                         ref_mae=round(float((g.ref - g.y).abs().mean()), 2)))
    T = pd.DataFrame(rows).set_index("type")
    print("\nRECIPES BY TYPE (bank, sum|err| / sum|ref err| within type)\n", T.to_string())
    # reweight bank types to the real Friday mix: kind score = sum over types of model error / sum of ref error
    mix = R[R.day == "20260918_1100"].type.value_counts(normalize=True)
    for name, m in [("bank mix", o.type.value_counts(normalize=True)), ("REAL Friday mix", mix)]:
        out = {}
        for k in rec:
            num = sum(mix_t * (rec[k][f.type == t] - f.y[f.type == t]).abs().mean() for t, mix_t in m.items())
            den = sum(mix_t * (f.ref[f.type == t] - f.y[f.type == t]).abs().mean() for t, mix_t in m.items())
            out[k] = round(num / den, 3)
        print(f"  reweighted to {name:16s}: {out}")
    R.to_csv(ROOT / "logs" / "fc_window_type_real.csv", index=False)


if __name__ == "__main__":
    main()
