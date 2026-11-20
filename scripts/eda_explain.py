"""Explainer figures and numbers for docs/data_explained.md (plain-language guide to the data).
  python scripts/eda_explain.py
Writes docs/eda/one_minute_dots.png and docs/eda/why_log.png, prints the numbers quoted in the guide."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "eda"
CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
COL = dict(zip(CAMS, plt.get_cmap("tab20").colors[:13]))
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
a = pd.concat([tr, te[te.id.isna()]])
W = {r: g.pivot_table(index="minute_of_day", columns="unit", values="people") for r, g in a.groupby("recording")}
DAY = "20260911_1100"


def hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


# ------------------------------------------------ 1. what one dot is: busy vs quiet camera, minute by minute
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
lo, hi = 720, 870  # 12:00-14:30, around dhuhr
for ax, c in zip(axs, ["cam_A", "cam_G"]):
    s = W[DAY][c].reindex(range(lo, hi))
    med = W[DAY][c].rolling(9, center=True, min_periods=5).median().reindex(range(lo, hi))
    rel = float(((s - med).abs() / med).median())
    ax.fill_between(med.index, med - 0.5 * np.sqrt(med), med + 0.5 * np.sqrt(med), color=COL[c], alpha=0.18, lw=0,
                    label="typical minute noise (0.5 x sqrt(level))")
    ax.plot(med.index, med.values, color=COL[c], lw=2, label="9-minute median (the signal)")
    ax.plot(s.index, s.values, "o", ms=3.2, color="0.25", label="one minute (mean of 30 counter frames)")
    ax.set_title(f"{c}  ({'busy' if c == 'cam_A' else 'quiet'}, median {s.median():.0f} people): "
                 f"a minute is off the signal by {rel:.0%} typically", fontsize=9, loc="left")
    ax.set_xticks(range(lo, hi + 1, 30), [hhmm(m) for m in range(lo, hi + 1, 30)])
    ax.set_ylabel("people in view")
    ax.set_ylim(0, None)
    print(f"{c}: median level {s.median():.1f}, median relative deviation from 9-min median {rel:.3f}")
axs[0].legend(frameon=False, fontsize=7, loc="center right")
fig.tight_layout(); fig.savefig(OUT / "one_minute_dots.png"); plt.close(fig)

# ------------------------------------------------ 2. why a log scale: raw vs log1p, same day, all cameras
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
w = W[DAY]
for c in w.columns:
    s = w[c].rolling(5, center=True, min_periods=3).mean()
    axs[0].plot(s.index, s.values, lw=1, color=COL[c], label=c[-1])
    axs[1].plot(s.index, np.log1p(s.values), lw=1, color=COL[c], label=c[-1])
axs[0].set_title("raw people: the busy cameras dominate, quiet ones are flat at the bottom", fontsize=9, loc="left")
axs[1].set_title("log(1 + people): every camera shows the same rises and falls", fontsize=9, loc="left")
axs[0].set_ylabel("people"); axs[1].set_ylabel("log(1 + people)")
for ax in axs:
    ax.set_xticks(range(660, 1290, 120), [hhmm(m) for m in range(660, 1290, 120)])
axs[1].legend(ncol=4, frameon=False, fontsize=7, title="camera", title_fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "why_log.png"); plt.close(fig)

# ------------------------------------------------ 3. who makes the error: last-value forecast error per camera
rows = []
for r in ["20260911_1100", "20260912_1100"]:
    w = W[r]
    for c in w.columns:
        y = w[c].reindex(range(660, 1275))
        for now in range(670, 1250, 10):
            for h in range(1, 16):
                if not np.isnan(y[now]) and not np.isnan(y[now + h]):
                    rows.append((c, abs(y[now + h] - y[now])))
e = pd.DataFrame(rows, columns=["cam", "err"]).groupby("cam").err.sum()
share = (e / e.sum()).sort_values(ascending=False)
print("share of last-value forecast error by camera (train days):", share.round(3).to_dict())
print("A+E+F share:", round(float(share[["cam_A", "cam_E", "cam_F"]].sum()), 3),
      "| B+C+D+G+H share:", round(float(share[["cam_B", "cam_C", "cam_D", "cam_G", "cam_H"]].sum()), 3))
lv = a.groupby("unit").people.median()
print("median level per camera:", lv.round(1).to_dict(), "| min people", a.people.min(), "| max", a.people.max())
