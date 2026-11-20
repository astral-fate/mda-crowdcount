"""Saturday plausibility audit (2026-11-20). READ-ONLY: changes no submission.
Draws every camera's timeline with our filled holes (v67s10final = final pick 1; v68hedge = pick 2 differs only on
Saturday forecast rows) and the host reference, scores every hole for implausible shapes, and writes a flipbook GIF of
the most unusual Saturday holes plus a contact sheet PNG for review.

Checks per hole (one hole = one forecast / hidden-future origin, or one run of consecutive missing / hidden minutes):
  start jump   |log(1+first predicted) - log(1+last released value before the hole)| (only when that value is <= 3 min
               before the hole; for forecast it is the value at `now`, which the model may use)
  end jump     same at the far edge, MISSING holes only (the released minute after a missing gap is allowed context)
  inner jump   largest minute-to-minute change inside the predicted hole
  Each jump is divided by that camera's 99th percentile of real one-minute changes on that day -> score; > 1 means
  "a jump bigger than 99% of the camera's real minutes".
  range        prediction above 1.5x the camera's highest released value that day, negative, or missing
  vs host ref  mean prediction / mean host reference over the hole
Diagnostic only (NEVER used to edit rows): `landing` = forecast at h=15 vs the camera's first released value when it
reopens at now+31. Editing Saturday forecast rows by eye from post-gap data would be indirect use of future
information (discussion 760486), so any change must be a rule validated on rehearsals first.
  python scripts/audit_saturday.py
"""
import datetime as dt
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prayer import prayer_times  # noqa: E402

OUT = ROOT / "docs" / "figures" / "sat_audit"
SAT, FRI = "20260919_1100", "20260918_1100"
DAY = {FRI: dt.date(2026, 9, 18), SAT: dt.date(2026, 9, 19)}
KINDS = ["forecast", "missing", "hidden", "hidden-future"]
COL = {"forecast": "#0072B2", "missing": "#009E73", "hidden": "#E69F00", "hidden-future": "#CC79A7"}  # Okabe-Ito
GREY, REFC = "#9a9a9a", "#222222"
NICE = {"forecast": "forecast", "missing": "missing", "hidden": "hidden camera", "hidden-future": "hidden-camera forecast"}


def hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def load():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    rd = lambda p: pd.read_csv(p).set_index("id").people  # noqa: E731
    ref = rd(ROOT / "data" / "raw" / "sample_submission.csv")
    v67 = rd(ROOT / "submissions" / "v67s10final.csv")
    v68 = rd(ROOT / "submissions" / "v68hedge.csv")
    h = te[te.id.notna()].copy()
    h["v67"], h["v68"], h["ref"] = h.id.map(v67), h.id.map(v68), h.id.map(ref)
    h = h.sort_values(["recording", "unit", "kind", "minute_of_day"])
    keys = []
    for (rec, u, k), g in h.groupby(["recording", "unit", "kind"], sort=False):
        if k in ("forecast", "hidden-future"):
            hid = g.now_minute_of_day.astype(int).astype(str)
        else:
            hid = (g.minute_of_day.diff() != 1).cumsum().astype(str)
        keys.append(rec + "|" + u + "|" + k + "|" + hid)
    h["hole"] = pd.concat(keys)
    rel = {(r, u): g.set_index("minute_of_day").people.sort_index()
           for (r, u), g in te[te.people.notna()].groupby(["recording", "unit"])}
    tr = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    trs = {(d, u): g.set_index("minute_of_day").people.sort_index() for (d, u), g in tr.groupby(["day", "unit"])}
    return te, h, rel, trs


def p99_change(s):
    s = s.sort_index()
    d = np.abs(np.diff(np.log1p(s.values)))[np.diff(s.index.values) == 1]
    return float(np.quantile(d, 0.99)) if len(d) > 20 else np.nan


def score_holes(h, rel, trs):
    q = {k: p99_change(s) for k, s in rel.items()}
    # a camera never released that day (Saturday camera D): use its typical change on the training days
    qtr = pd.Series({k: p99_change(s) for k, s in trs.items()}).groupby(level=1).median().to_dict()
    rows = []
    for hole, g in h.groupby("hole", sort=False):
        rec, u, k, _ = hole.split("|")
        g = g.sort_values("minute_of_day")
        t, p = g.minute_of_day.values, g.v67.values
        s = rel.get((rec, u), pd.Series(dtype=float))
        p99 = q.get((rec, u), np.nan)
        if not np.isfinite(p99):
            p99 = qtr.get(u, np.nan)
        lp = np.log1p(np.clip(p, 0, None))
        if k in ("forecast", "hidden-future"):
            now = int(g.now_minute_of_day.iloc[0])
            left = s[s.index <= now]
            lt = now
        else:
            now, left, lt = None, s[s.index < t[0]], t[0] - 1
        jl = jr = land = np.nan
        if len(left) and lt - left.index[-1] <= 3:
            jl = abs(lp[0] - np.log1p(left.iloc[-1]))
        right = s[s.index > t[-1]]
        if k == "missing" and len(right) and right.index[0] - t[-1] <= 3:
            jr = abs(lp[-1] - np.log1p(right.iloc[0]))
        if k == "forecast" and len(right):
            land = float(right.iloc[0])
        inner = float(np.max(np.abs(np.diff(lp)))) if len(p) > 1 else 0.0
        sc = np.nanmax([jl / p99, jr / p99, inner / p99]) if np.isfinite(p99) else np.nan
        hi = (s.max() * 1.5) if len(s) else np.inf
        rows.append(dict(hole=hole, recording=rec, unit=u, kind=k, now=now, start=int(t[0]), end=int(t[-1]),
                         n=len(g), pred_mean=float(np.mean(p)), ref_mean=float(g.ref.mean()),
                         ratio_ref=float(np.mean(p) / max(g.ref.mean(), 1e-9)),
                         start_jump=jl / p99 if np.isfinite(p99) else np.nan,
                         end_jump=jr / p99 if np.isfinite(p99) else np.nan,
                         inner_jump=inner / p99 if np.isfinite(p99) else np.nan, score=sc,
                         bad_range=bool(np.isnan(p).any() or (p < 0).any() or (p > hi).any()),
                         last_released=float(left.iloc[-1]) if len(left) else np.nan,
                         landing=land, pred_h15=float(p[-1]) if k == "forecast" else np.nan,
                         v68_diff=float(np.mean(np.abs(g.v68.values - p) / np.maximum(p, 1)))))
    return pd.DataFrame(rows)


def prayer_lines(ax, rec, labels=False):
    pt = prayer_times(DAY[rec])
    for name in ("dhuhr", "asr", "maghrib", "isha"):
        ax.axvline(pt[name], color="#bbbbbb", lw=0.8, ls=":", zorder=0)
        if labels:
            ax.text(pt[name], 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=9, color="#666666")


def draw_holes(ax, h, rec, u, which="v67", lw=1.6):
    for hole, g in h[(h.recording == rec) & (h.unit == u)].groupby("hole"):
        g = g.sort_values("minute_of_day")
        k = g.kind.iloc[0]
        ax.plot(g.minute_of_day, g[which], color=COL[k], lw=lw, zorder=3)
        ax.plot(g.minute_of_day, g.ref, color=REFC, lw=0.7, ls=(0, (2, 2)), zorder=2)


def overview(te, h, rel, S, rec, path, top):
    units = sorted(te.unit.unique())
    lo, hi = te[te.recording == rec].minute_of_day.agg(["min", "max"])
    fig, axes = plt.subplots(len(units), 1, figsize=(16, 1.5 * len(units) + 1.2), sharex=True)
    for i, (ax, u) in enumerate(zip(axes, units)):
        s = rel.get((rec, u))
        if s is not None:
            s = s.reindex(range(int(lo), int(hi) + 1))
            ax.plot(s.index, s.values, color=GREY, lw=0.9, zorder=1)
        draw_holes(ax, h, rec, u)
        prayer_lines(ax, rec, labels=(i == 0))
        for r, row in top[top.unit == u].iterrows():
            ax.annotate(str(r), (row.start, ax.get_ylim()[1]), fontsize=8, color="#b00020", ha="center", va="top",
                        fontweight="bold")
        ax.set_ylabel(u.replace("cam_", "camera "), rotation=0, ha="right", va="center", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ticks = list(range(int(np.ceil(lo / 60) * 60), int(hi) + 1, 60))
    axes[-1].set_xticks(ticks, [hhmm(t) for t in ticks])
    handles = [plt.Line2D([], [], color=GREY, lw=1.5, label="released by the host (real counts)")]
    handles += [plt.Line2D([], [], color=COL[k], lw=2, label=f"our fill: {NICE[k]}") for k in KINDS]
    handles += [plt.Line2D([], [], color=REFC, lw=1, ls=(0, (2, 2)), label="host reference (score = 1.0)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
    day = "Saturday 19 Sep (PRIVATE board)" if rec == SAT else "Friday 18 Sep (public board)"
    fig.suptitle(f"{day}: every camera, people per minute. Red numbers = the most unusual holes (see flipbook)",
                 y=0.985, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def hole_frame(h, rel, row, rank, size=(9, 4.2), small=False):
    rec, u, k = row.recording, row.unit, row.kind
    a, b = row.start - 45, row.end + 45
    fig, ax = plt.subplots(figsize=size)
    s = rel.get((rec, u))
    if s is not None:
        s = s.reindex(range(int(a), int(b) + 1))
        ax.plot(s.index, s.values, color=GREY, lw=1.4, marker="o", ms=2, label="released (real)")
    g = h[h.hole == row.hole].sort_values("minute_of_day")
    ax.plot(g.minute_of_day, g.v67, color=COL[k], lw=2.2, label="final pick 1 (v67)")
    if k == "forecast" and row.v68_diff > 1e-6:
        ax.plot(g.minute_of_day, g.v68, color=COL[k], lw=1.4, ls="--", label="final pick 2 (v68hedge)")
    ax.plot(g.minute_of_day, g.ref, color=REFC, lw=0.9, ls=(0, (2, 2)), label="host reference")
    if row.now is not None and np.isfinite(row.now if row.now is not None else np.nan):
        ax.axvspan(row.now + 0.5, row.now + 30.5, color="#f2f2f2", zorder=0)
        ax.axvline(row.now, color="#555555", lw=0.8)
        ax.text(row.now, 1.01, "now", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#555555")
    prayer_lines(ax, rec)
    ax.set_xlim(a, b)
    ticks = list(range(int(np.ceil(a / 15) * 15), int(b) + 1, 15))
    ax.set_xticks(ticks, [hhmm(t) for t in ticks])
    ax.spines[["top", "right"]].set_visible(False)
    why = []
    for c, w in (("start_jump", "jump at start"), ("end_jump", "jump at end"), ("inner_jump", "jump inside")):
        if np.isfinite(row[c]) and row[c] >= 1:
            why.append(f"{w} {row[c]:.1f}x")
    why.append(f"vs host ref {row.ratio_ref:.2f}x")
    day = "Sat" if rec == SAT else "Fri"
    ax.set_title(f"#{rank}  {day} {u.replace('cam_', 'camera ')}  {NICE[k]}  {hhmm(row.start)}-{hhmm(row.end)}\n"
                 + ", ".join(why), fontsize=9 if small else 11, loc="left")
    if not small:
        ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_ylabel("people / minute", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    te, h, rel, trs = load()
    assert h.v67.notna().all() and h.ref.notna().all() and h.v68.notna().all()
    S = score_holes(h, rel, trs)
    S.to_csv(ROOT / "logs" / "audit_saturday_holes.csv", index=False)
    # summary per day x kind
    S["flag1"], S["flag2"] = S.score > 1, S.score > 2
    summ = S.groupby(["recording", "kind"]).agg(
        holes=("hole", "size"), rows=("n", "sum"), score_med=("score", "median"),
        over_p99=("flag1", "mean"), over_2x_p99=("flag2", "mean"), bad_range=("bad_range", "sum"),
        ref_ratio_p5=("ratio_ref", lambda x: x.quantile(0.05)), ref_ratio_med=("ratio_ref", "median"),
        ref_ratio_p95=("ratio_ref", lambda x: x.quantile(0.95)))
    print(summ.round(3).to_string())
    fc = S[S.kind == "forecast"].dropna(subset=["landing"]).copy()
    fc["land_logerr"] = np.abs(np.log1p(fc.pred_h15) - np.log1p(fc.landing))
    fc["land_logerr_ref"] = np.nan
    print("forecast landing |log| gap (diagnostic only):",
          fc.groupby("recording").land_logerr.median().round(3).to_dict())
    # D continuity (Saturday + Friday hidden camera(s))
    rows = []
    for rec in (FRI, SAT):
        for u in sorted(h[(h.recording == rec) & (h.kind == "hidden-future")].unit.unique()):
            hid = h[(h.recording == rec) & (h.unit == u) & (h.kind == "hidden")].set_index("minute_of_day").v67
            hf = h[(h.recording == rec) & (h.unit == u) & (h.kind == "hidden-future")]
            for now, g in hf.groupby("now_minute_of_day"):
                g = g.sort_values("minute_of_day")
                before = hid.reindex(range(int(now) - 2, int(now) + 1)).mean()
                nxt = hid[hid.index > now + 30]                 # the camera's hole resumes after the blackout
                after = nxt.iloc[:3].mean() if len(nxt) and nxt.index[0] <= now + 33 else np.nan
                rows.append(dict(recording=rec, unit=u, now=hhmm(now), hidden_before=before, hf_first=g.v67.iloc[0],
                                 hf_last=g.v67.iloc[-1], hidden_after=after))
    C = pd.DataFrame(rows)
    C["step_in"] = C.hf_first / C.hidden_before
    C["step_out"] = C.hidden_after / C.hf_last
    print(C.round(2).to_string(index=False))
    C.to_csv(ROOT / "logs" / "audit_saturday_D.csv", index=False)
    # top suspicious Saturday holes
    top = S[S.recording == SAT].sort_values("score", ascending=False).head(24).reset_index(drop=True)
    top.index = top.index + 1
    print(top[["unit", "kind", "start", "end", "n", "start_jump", "end_jump", "inner_jump", "ratio_ref"]]
          .round(2).to_string())
    overview(te, h, rel, S, SAT, OUT / "sat_overview.png", top.head(12))
    overview(te, h, rel, S, FRI, OUT / "fri_overview.png", pd.DataFrame(columns=["unit", "start"]))
    # camera D close-up for the whole Saturday
    fig, ax = plt.subplots(figsize=(16, 4))
    draw_holes(ax, h, SAT, "cam_D")
    for now in h[(h.recording == SAT) & (h.unit == "cam_D") & (h.kind == "hidden-future")].now_minute_of_day.unique():
        ax.axvline(now, color="#555555", lw=0.6)
    prayer_lines(ax, SAT, labels=True)
    ticks = list(range(660, 1275, 60))
    ax.set_xticks(ticks, [hhmm(t) for t in ticks])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Saturday camera D (never released): hidden fill (orange) and hidden-camera forecast after each "
                 "'now' (pink, grey lines); dashed = host reference", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "sat_camD.png", dpi=110)
    plt.close(fig)
    # camera D level check: D / F ratio per hour on real days vs our Saturday fill vs the host reference
    def ratio(dser, fser):
        r = (dser / fser).replace([np.inf, -np.inf], np.nan).dropna()
        r = r[r.index >= 660]
        return r.groupby((r.index // 60) * 60).median()
    R = {}
    for d in sorted({d for d, _ in trs}):
        if (d, "cam_D") in trs and (d, "cam_F") in trs:
            R[f"{d[5:]} real ({pd.Timestamp(d).day_name()[:3]})"] = ratio(trs[(d, "cam_D")], trs[(d, "cam_F")])
    R["09-18 real (Fri, test day)"] = ratio(rel[(FRI, "cam_D")], rel[(FRI, "cam_F")])
    hs = h[(h.recording == SAT) & (h.unit == "cam_D")].set_index("minute_of_day")
    R["09-19 OUR fill (Sat, private)"] = ratio(hs.v67, rel[(SAT, "cam_F")])
    R["09-19 host reference"] = ratio(hs.ref, rel[(SAT, "cam_F")])
    T = pd.DataFrame(R)
    T.index = [hhmm(i) for i in T.index]
    T.round(3).to_csv(ROOT / "logs" / "audit_saturday_DF_ratio.csv")
    print(T.round(3).to_string())
    fig, ax = plt.subplots(figsize=(11, 4.6))
    greys = ["#c9c9c9", "#a9a9a9", "#8a8a8a", "#6b6b6b", "#4d4d4d"]
    real = [c for c in T.columns if "real" in c]
    for c, gc in zip(real, greys):
        ax.plot(T.index, T[c], color=gc, lw=1.3, marker="o", ms=3)
        last = T[c].last_valid_index()
        ax.annotate(c, (last, T[c][last]), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#555555",
                    va="center")
    ax.plot(T.index, T.iloc[:, -2], color=COL["hidden"], lw=2.6, marker="o", ms=5, label=T.columns[-2])
    ax.plot(T.index, T.iloc[:, -1], color=REFC, lw=1.2, ls=(0, (3, 2)), marker="s", ms=3, label=T.columns[-1])
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_ylabel("camera D / camera F (hourly median)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_title("Is our Saturday camera D the right size? Grey = real days, orange = our fill, dashed = host reference",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "sat_camD_ratio.png", dpi=110)
    plt.close(fig)
    # contact sheet (top 12) and flipbook GIF (top 24)
    fig = plt.figure(figsize=(18, 16))
    for i, (r, row) in enumerate(top.head(12).iterrows()):
        f = hole_frame(h, rel, row, r, size=(6, 3.4), small=True)
        buf = io.BytesIO(); f.savefig(buf, dpi=90); plt.close(f); buf.seek(0)
        ax = fig.add_subplot(4, 3, i + 1); ax.imshow(Image.open(buf)); ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "sat_top12_sheet.png", dpi=100)
    plt.close(fig)
    frames = []
    for r, row in top.iterrows():
        f = hole_frame(h, rel, row, r)
        buf = io.BytesIO(); f.savefig(buf, dpi=95); plt.close(f); buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
    frames[0].save(OUT / "sat_flipbook.gif", save_all=True, append_images=frames[1:], duration=1800, loop=0)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
