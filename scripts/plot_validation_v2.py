"""Chart for docs/validation_v2.md: each check's estimate vs the public score, one panel per check.
A check that agrees with the leaderboard puts the dots on a rising line (same order as public)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E = pd.read_csv(ROOT / "logs" / "backtest_estimates.csv")
Sm = pd.read_csv(ROOT / "logs" / "backtest_summary.csv").set_index("check")
panels = ["test days only", "old: 4 days (A, B + test days)", "new without short pieces", "new: all copies"]
INK, MUTED, GRID, DOT = "#1f2328", "#59636e", "#e6e8eb", "#2a6fdb"
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharex=True)
for ax, chk in zip(axes, panels):
    g = E[E.check == chk]
    ax.scatter(g.public, g.estimate, s=46, color=DOT, edgecolor="white", linewidth=2, zorder=3)
    for r in g.itertuples():
        ax.annotate(r.recipe, (r.public, r.estimate), xytext=(5, 3), textcoords="offset points", fontsize=8, color=MUTED)
    s = Sm.loc[chk]
    ax.set_title(f"{chk}\n{int(s.pairs_right)}/{int(s.pairs_total)} big changes right, rank corr {s.spearman:.2f}",
                 fontsize=9.5, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("public leaderboard score", fontsize=8.5, color=MUTED)
axes[0].set_ylabel("validation estimate", fontsize=8.5, color=MUTED)
fig.suptitle("Does the validation check order the 9 submissions like the leaderboard? (lower = better on both axes)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
out = ROOT / "docs" / "eda" / "validation_v2.png"
fig.savefig(out, dpi=130, facecolor="white"); print("wrote", out)
