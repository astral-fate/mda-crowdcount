"""Paper / README figures, computed from the repository's own records (no hand-typed scores).

Inputs
  docs/ablation_log.json                      public-leaderboard chain up to v62final (217 records)
  docs/paper/data/kaggle_submissions_team.csv Kaggle CLI export of the merged team's submissions (chain v63+, probes)
  docs/paper/data/saturday_tests.csv          Saturday (private-board) rehearsal tests, one row per pre-registered test
  data/raw/train.csv, src/prayer.py           data overview (needs the competition data locally)
Outputs: docs/paper/figures/fig*.{pdf,png}
  python scripts/paper_figures.py
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "paper" / "figures"
DATA = ROOT / "docs" / "paper" / "data"
P = {"blue": "#0F4D92", "blue2": "#3775BA", "green": "#8BCF8B", "green2": "#AADCA9", "red": "#B64342",
     "red2": "#E9A6A1", "neutral": "#CFCECE", "gold": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E", "ink": "#222222"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"], "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4, "axes.labelsize": 11,
        "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False, "xtick.major.width": 1.2,
        "ytick.major.width": 1.2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


def chain():
    """Public score of every file that became the new best, in order."""
    recs = json.load(open(ROOT / "docs" / "ablation_log.json", encoding="utf-8"))["records"]
    pub = {}
    for r in recs:
        k = re.sub(r"[*`]", "", r.get("submission") or "").split(" ")[0]
        v = str(r.get("public", "")).replace("*", "")
        if k and re.fullmatch(r"0\.\d+", v):
            pub.setdefault(k, float(v))
    k = pd.read_csv(DATA / "kaggle_submissions_team.csv")
    for f, s in zip(k.fileName.str[:-4], pd.to_numeric(k.publicScore, errors="coerce")):
        if pd.notna(s):
            pub.setdefault(f, float(s))
    steps = [("lgbm_v1", "M"), ("lgbm_v3", "M"), ("ens_v6_chr", "M"), ("v9", "M"), ("v10", "M"), ("v22fm", "M"),
             ("v27ms", "M"), ("v36shr", "M"), ("v47", "M"), ("v54", "P"), ("v57hf", "P"), ("v59", "P"), ("v60", "P"),
             ("v62final", "P"), ("v63as10final", "P"), ("v64s10final", "P"), ("v65s10final", "P"),
             ("v66s10final", "P"), ("v67s10final", "P")]
    missing = [s for s, _ in steps if s not in pub]
    assert not missing, f"no public score for {missing}"
    return [(s, t, pub[s]) for s, t in steps], k


def fig_chain(steps):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(steps))
    y = np.array([s for _, _, s in steps])
    ax.axhline(1.0, color=P["neutral"], lw=1.2, ls="--")
    ax.text(0, 0.993, "host reference = 1.0", va="top", fontsize=9, color="#777")
    for i in range(1, len(steps)):
        c = P["blue"] if steps[i][1] == "M" else P["red"]
        ax.plot([i - 1, i], [y[i - 1], y[i]], color=c, lw=2.4)
    ax.plot([-0.6, 0], [1.0, y[0]], color=P["blue"], lw=2.4)
    for i, (n, t, s) in enumerate(steps):
        ax.scatter(i, s, s=34, color=P["blue"] if t == "M" else P["red"], zorder=3)
    ax.axhspan(0.64, 0.66, color=P["green2"], alpha=0.55, lw=0)
    ax.text(len(steps) - 0.5, 0.65, "Saturday (private)\nestimate 0.64-0.66", ha="right", va="center", fontsize=9)
    m = [i for i, (_, t, _) in enumerate(steps) if t == "M"][-1]
    ax.annotate(f"modelling: 1.000 -> {y[m]:.3f}", (m, y[m]), (m - 3.2, 0.80), fontsize=10, color=P["blue"],
                arrowprops=dict(arrowstyle="-", color=P["blue"], lw=0.8))
    ax.annotate(f"Friday leaderboard probing: {y[m]:.3f} -> {y[-1]:.3f}", (len(steps) - 1, y[-1]),
                (m + 0.3, 0.585), fontsize=10, color=P["red"], arrowprops=dict(arrowstyle="-", color=P["red"], lw=0.8))
    ax.set_xticks(x, [n.replace("s10final", "").replace("final", "f") for n, _, _ in steps], rotation=55,
                  ha="right", fontsize=8.5)
    ax.set_ylabel("public score (lower is better)")
    ax.set_ylim(0.56, 1.02)
    ax.set_xlim(-0.8, len(steps) - 0.3)
    save(fig, "fig2_score_chain")


def fig_probes(k):
    """Forecast-origin probes on base v54 (0.701): public change per scale factor."""
    k = k.assign(name=k.fileName.str[:-4], s=pd.to_numeric(k.publicScore, errors="coerce")).dropna(subset=["s"])
    rows = []
    for n, s in zip(k.name, k.s):
        m = re.fullmatch(r"lbf_(\d{4})_(dn|up|x80)", n)
        if m:
            rows.append((m.group(1), {"dn": 0.9, "up": 1.1, "x80": 0.8}[m.group(2)], s - 0.701))
    if not rows:
        return
    d = pd.DataFrame(rows, columns=["origin", "scale", "delta"]).drop_duplicates(["origin", "scale"])
    origins = sorted(d.origin.unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    col = {0.8: P["violet"], 0.9: P["blue"], 1.1: P["red"]}
    for i, o in enumerate(origins):
        g = d[d.origin == o]
        ax.plot([g.delta.min(), g.delta.max()], [i, i], color=P["neutral"], lw=2, zorder=1)
        for sc, dl in zip(g.scale, g.delta):
            ax.scatter(dl, i, color=col[sc], s=46, zorder=3)
    ax.axvline(0, color=P["ink"], lw=1)
    ax.axvspan(-0.001, 0.001, color=P["neutral"], alpha=0.35, lw=0)
    ax.set_yticks(range(len(origins)), [f"{o[:2]}:{o[2:]}" for o in origins])
    ax.set_xlabel("public score change vs base v54 (0.701); left = better")
    ax.set_ylabel("Friday forecast origin")
    for sc, c in col.items():
        ax.scatter([], [], color=c, label=f"all rows x{sc:.1f}")
    ax.legend(loc="upper left", fontsize=9)
    ax.text(0, len(origins) - 0.4, "rounding\nnoise", ha="center", fontsize=8, color="#666")
    save(fig, "fig4_forecast_probes")


def fig_saturday():
    t = pd.read_csv(DATA / "saturday_tests.csv")
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    ax.axvspan(-0.05, -0.01, color=P["green2"], alpha=0.45, lw=0)
    ax.axvline(-0.01, color=P["green"], lw=1.6, ls="--")
    ax.axvline(0, color=P["ink"], lw=1)
    kc = {"hidden": P["blue"], "hidden-future": P["teal"], "forecast": P["violet"], "missing": P["red2"]}
    tag = {"G61": "  [adopted, seed rule]", "G45": "  [pick 2 only]", "G76": "  [pick 2 only]", "G77": "  [pick 2 only]", "G78b": "  [pick 2 only]"}
    for i, r in t.iterrows():
        ax.barh(i, r.delta_vs_prod, color=kc[r.kind], height=0.6)
        ax.text(max(r.delta_vs_prod, 0) + 0.0012, i, f"{r.cells_better}/{r.cells_total}", va="center", fontsize=8.5)
    lab = [f"{r.id}  {r.idea}" + tag.get(r.id, "") for r in t.itertuples()]
    ax.set_yticks(range(len(t)), lab, fontsize=8.5)
    ax.set_xlim(-0.016, 0.046)
    ax.set_xlabel("rehearsal score change vs production (left = better)")
    ax.text(-0.0155, len(t) - 0.4, "pass bar\n< -0.01", fontsize=8.5, color="#2f6b2f", va="top")
    ax.legend(handles=[Patch(color=c, label=n) for n, c in kc.items()], loc="lower right", fontsize=9,
              title="hole kind", title_fontsize=9)
    save(fig, "fig5_saturday_tests")


def fig_data():
    from prayer import prayer_times
    t = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    day = "2026-09-12"
    g = t[t.day == day].pivot_table(index="minute_of_day", columns="unit", values="people")
    fig, ax = plt.subplots(figsize=(10, 4))
    cols = [P["blue"], P["red"], P["teal"], P["violet"], P["green"], "#E39B3B", "#6C6C6C", P["blue2"]]
    for c, col in zip(sorted(g.columns), cols):
        s = g[c].rolling(5, center=True, min_periods=1).median()
        ax.plot(g.index / 60, s, lw=1.4, color=col, label=c.replace("cam_", ""))
    pt = prayer_times(date.fromisoformat(day))
    for n in ("dhuhr", "asr", "maghrib", "isha"):
        ax.axvline(pt[n] / 60, color=P["gold"], lw=2.2, alpha=0.8, zorder=0)
        ax.text(pt[n] / 60, ax.get_ylim()[1] if False else 0.98, n, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=9, color="#8a6d00")
    ax.set_yscale("log")
    ax.set_xlabel("time of day (h, Madinah)")
    ax.set_ylabel("people per minute (5-min median, log)")
    ax.legend(ncol=8, loc="lower center", bbox_to_anchor=(0.5, -0.38), fontsize=9, title="camera")
    save(fig, "fig1_data_day")


def box(ax, x, y, w, h, text, fc, fs=9.5, tc="white", ec="none", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.0))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight,
                linespacing=1.35)


def arrow(ax, a, b, color="#555"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0,
                                          mutation_scale=11))


# model families, one colour each (same colour wherever the family appears)
FAM = {"GBM": "#6B6B6B", "Chronos-2 (fine-tuned)": P["blue2"], "Zero-shot forecasters": P["teal"],
       "TabPFN": P["violet"], "Chronos gap filler": "#8FB3DD"}


def fig_arch():
    fig, ax = plt.subplots(figsize=(12.6, 5.9))
    ax.set_xlim(0, 12.6); ax.set_ylim(-0.75, 5.75); ax.axis("off")
    line = dict(color="#555", lw=1.3, solid_capstyle="butt")
    # column headers
    for x, t in [(1.05, "Input"), (3.4, "Hole kind"), (7.375, "Model and blend weights"), (11.6, "Output")]:
        ax.text(x, 5.55, t, ha="center", va="center", fontsize=10.5, weight="bold", color=P["ink"])
    ax.plot([0.1, 12.5], [5.3, 5.3], color="#BBB", lw=0.8)
    rows = [  # kind, sub, description, [(family, weight, label)]
        ("Forecast", "1–15 min after now", "zero-shot trio = Chronos-2, TimesFM-2.5 and Moirai-2, averaged",
         [("GBM", .10, "10%"), ("Chronos-2 (fine-tuned)", .125, "12.5%"),
          ("Zero-shot forecasters", .375, "zero-shot trio 37.5%"),
          ("TabPFN", .40, "TabPFN v2 40%")]),
        ("Missing", "5–20 min gaps", "all three trained on simulated gaps of the test day itself",
         [("GBM", .4, "GBM 40%"), ("TabPFN", .4, "TabPFN 40%"), ("Chronos gap filler", .2, "20%")]),
        ("Hidden", "camera dark all day", "six TabPFN generations, 1/6 each, + Rawdah 20-min slot rhythm",
         [("TabPFN", 1 / 6, g) for g in ("v2", "2.5", "2.6", "3", "3.5", "auto")]),
        ("Hidden-future", "dark camera, after now", "GBM alone: 10 LightGBM + 3 CatBoost seeds, L1 objective",
         [("GBM", 1.0, "GBM 100%")]),
    ]
    h, gap, top = 1.0, 0.27, 4.15
    ys = [top - i * (h + gap) for i in range(4)]
    mid = [y + h / 2 for y in ys]
    cy = (mid[0] + mid[-1]) / 2
    # input
    box(ax, 0.1, cy - 0.75, 1.9, 1.5, "13 cameras\nper-minute counts\n+ prayer clock\n(Umm al-Qura)", P["ink"], fs=9.5)
    # left bus
    bx = 2.15
    ax.plot([2.0, bx], [cy, cy], **line)
    ax.plot([bx, bx], [mid[-1], mid[0]], **line)
    mx0, mw = 4.75, 5.25
    for i, ((k, sub, desc, parts), y, m) in enumerate(zip(rows, ys, mid)):
        arrow(ax, (bx, m), (2.35, m))
        box(ax, 2.35, y, 2.1, h, "", P["blue"])
        ax.text(3.4, m + 0.16, k, ha="center", va="center", fontsize=10.5, color="white", weight="bold")
        ax.text(3.4, m - 0.2, sub, ha="center", va="center", fontsize=8.6, color="#DCE7F5")
        arrow(ax, (4.45, m), (mx0, m))
        box(ax, mx0, y, mw, h, "", "#F3F6FA", ec="#D5DEEA")
        ax.text(mx0 + 0.15, y + h - 0.2, desc, ha="left", va="center", fontsize=8.2, color=P["ink"])
        # stacked weight bar
        x, bw, by, bh = mx0 + 0.15, mw - 0.3, y + 0.14, 0.42
        for fam, w, lab in parts:
            ww = bw * w
            ax.add_patch(plt.Rectangle((x, by), ww, bh, fc=FAM[fam], ec="white", lw=1.2))
            ax.text(x + ww / 2, by + bh / 2, lab, ha="center", va="center", fontsize=7.6, color="white",
                    weight="bold")
            x += ww
        ax.plot([mx0 + mw, 10.2], [m, m], **line)
    # right bus -> output
    rx = 10.2
    ax.plot([rx, rx], [mid[-1], mid[0]], **line)
    arrow(ax, (rx, cy), (10.7, cy))
    box(ax, 10.7, cy - 0.75, 1.8, 1.5, "", P["teal"])
    ax.text(11.6, cy + 0.38, "Submission", ha="center", va="center", fontsize=10.5, color="white", weight="bold")
    ax.text(11.6, cy - 0.18, "score = mean over\n4 hole kinds of\nMAE / host MAE", ha="center", va="center",
            fontsize=8.6, color="white", linespacing=1.3)
    # legend + footnote
    hs = [Patch(fc=c, ec="none", label=f) for f, c in FAM.items()]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=5, fontsize=8.6, handlelength=1.2,
              handleheight=1.0, columnspacing=1.6, frameon=False)
    ax.text(6.3, -0.68, "Every component passed a pre-registered rehearsal test (better by > 0.01 on most held-out "
            "days) before it entered the Saturday file.", ha="center", fontsize=8.6, color="#555", style="italic")
    save(fig, "fig3_architecture")


def main():
    style()
    steps, k = chain()
    fig_chain(steps)
    fig_probes(k)
    fig_saturday()
    fig_arch()
    if (ROOT / "data" / "raw" / "train.csv").exists():
        fig_data()
    pd.DataFrame(steps, columns=["file", "type", "public"]).to_csv(DATA / "public_chain.csv", index=False)


if __name__ == "__main__":
    main()
