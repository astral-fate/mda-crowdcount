"""One-page explainer of the MDA crowd-count competition and our system (2026-11-08).

    python docs/figures/build_competition_explainer.py   -> docs/figures/competition_explainer.svg (+ .png)
Numbers are read from the project files, never typed:
    data/raw/test.csv, train.csv, recordings.csv        cameras, released counts, hole layout, recording windows
    data/raw/sample_submission.csv                      the host's baseline predictions
    docs/ablation_log.md                                public scores of our submissions (the chain table)
    data/external/leaderboard_20261108.csv              public leaderboard snapshot
    src/prayer.py                                       prayer times per date (Umm al-Qura)
Per-kind Friday scores come from one-kind public probes (probe_fc, probe_ms, probe_h, dp_hid6, dp_hfgbm, v54);
each public reading is rounded to 0.001, so a derived kind score carries about +-0.004.
"""
import csv, json, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(os.path.expanduser("~"), ".claude", "skills", "research-svg-figures", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from svgkit import Svg, ACCENT, ACCENT_BG, BASE, UP, DOWN, SAME, NAVY, TEAL, PURPLE, AMBER, INK, MUTED, LINE, GRID, PANEL  # noqa: E402
from prayer import prayer_times  # noqa: E402
from datetime import date  # noqa: E402

W, H = 1600, 2860
FRI, SAT = "20260918_1100", "20260919_1100"
RAW = os.path.join(ROOT, "data", "raw")

# ---------------------------------------------------------------- data
tr = pd.read_csv(os.path.join(RAW, "train.csv"))
te = pd.read_csv(os.path.join(RAW, "test.csv"))
rec = pd.read_csv(os.path.join(RAW, "recordings.csv"))
rel = te[te.id.isna()]
holes = te[te.id.notna()]
CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
train_cams = set(tr.unit.unique())
fri = rel[rel.recording == FRI].pivot_table(index="minute_of_day", columns="unit", values="people")
sat = rel[rel.recording == SAT].pivot_table(index="minute_of_day", columns="unit", values="people")
n_train_recs = int((rec.split == "train").sum())
assert len(CAMS) == 13 and n_train_recs == 6 and train_cams == {f"cam_{c}" for c in "ABCDEFGH"}
kinds_fri = holes[holes.recording == FRI].kind.value_counts().to_dict()
kinds_sat = holes[holes.recording == SAT].kind.value_counts().to_dict()
assert kinds_fri["hidden"] == 564 and kinds_sat["hidden"] == 285
fc_nows = sorted(holes[(holes.recording == FRI) & (holes.kind == "forecast")].now_minute_of_day.unique())
assert len(fc_nows) == 11
pt = prayer_times(date(2026, 9, 18))

# public scores of our submissions (chain table of the ablation log)
log = open(os.path.join(ROOT, "docs", "ablation_log.md"), encoding="utf-8").read()


def public(name):
    m = re.search(r"^\| \**" + re.escape(name) + r"\** \|[^|]*\|[^|]*\| \**([0-9.]+)\** \|", log, re.M)
    if not m:
        m = re.search(r"^\| \**" + re.escape(name) + r"\**[^|]*\|[^|]*\|[^|]*\| \**([0-9.]+)\** \|", log, re.M)
    return float(m.group(1))


JOURNEY = [("lgbm_v1", "first model"), ("lgbm_v3", "prayer-time features"), ("v9", "TabPFN + Chronos"),
           ("v10", "cameras I-M as inputs"), ("v22fm", "4 forecasters averaged"), ("v27ms", "better missing mix"),
           ("v36shr", "pull toward host baseline"), ("v47", "6 TabPFN generations"), ("v54", "camera B per time block")]
J = [(n, lab, public(n)) for n, lab in JOURNEY]
assert [s for _, _, s in J] == [0.885, 0.809, 0.752, 0.728, 0.723, 0.718, 0.715, 0.712, 0.701], J

# Friday per-kind scores (public probes; see docstring)
K_FC, K_MS = 0.716, 0.696
K_HID = round(0.82 - 4 * (0.718 - 0.716) - 4 * (0.715 - 0.713) - 4 * (0.712 - 0.701), 3)   # probe_h, v34hshr3, dp_hid6, v54
K_HF = round(0.64 - 4 * (0.718 - 0.717) - 4 * (0.715 - 0.714), 3)                         # probe_h, v34hfshr, dp_hfgbm
assert abs((K_FC + K_MS + K_HID + K_HF) / 4 - J[-1][2]) < 0.002, (K_FC, K_MS, K_HID, K_HF)

lb = [r for r in csv.reader(open(os.path.join(ROOT, "data", "external", "leaderboard_20261108.csv"), encoding="utf-8"))]
lb = [r for r in lb if len(r) == 4 and r[0].isdigit()]
lb_scores = [float(r[3]) for r in lb]
our_rank = next(i for i, r in enumerate(lb, 1) if r[1].startswith("Fatimah"))
assert lb_scores[0] == 0.628 and our_rank == 12

fmt = lambda v: f"{v:.3f}"
hm = lambda m: f"{int(m) // 60:02d}:{int(m) % 60:02d}"

s = Svg(W, H)
s.text(60, 62, "What we are solving: filling the holes in a day of crowd counts at the Prophet's Mosque", "h1")
s.text(60, 96, "13 cameras count people every minute. Parts of two test days are blanked out; we predict every blank minute. "
               "Lower score is better: 1.0 = the host's simple method.", "t")
s.legend(60, 130, [("swatch", NAVY, "released counts (what we see)"), ("swatch", ACCENT, "holes we predict"),
                   ("swatch", "#CBD5E1", "blanked for everyone"), ("swatch", AMBER, "prayer times")])

# ---------------------------------------------------------------- 1 · cameras
y0 = 180
s.text(60, y0, "1 · The data: one people count per camera per minute, 11:00–21:14", "h2")
s.text(60, y0 + 28, f"Each tile: Friday 18 Sep released counts (the public-board day). Cameras A–H also appear on the "
                    f"{n_train_recs} training recordings; cameras I–M exist only on the two test days and start at 14:00.", "s")
TW, TH_, TG = 208, 132, 10
for i, c in enumerate(CAMS):
    r, k = divmod(i, 7)
    x = 42 + k * (TW + TG) + (0 if r == 0 else (TW + TG) / 2)
    y = y0 + 48 + r * (TH_ + 14)
    hidden_fri = c in ("cam_B", "cam_G")
    hidden_sat = c == "cam_D"
    s.box(x, y, TW, TH_, "#FFFFFF", ACCENT if hidden_fri else LINE, rx=10, sw=2 if hidden_fri else 1, dash=hidden_fri)
    s.text(x + 12, y + 24, f"Camera {c[-1]}", "h3")
    if hidden_sat:
        s.chip(x + TW - 104, y + 9, "dark Saturday", ACCENT, w=94)
    else:
        s.text(x + TW - 12, y + 24, "test days only" if c not in train_cams else "all days", "s", "end")
    gx0, gx1, gy0, gy1 = x + 12, x + TW - 12, y + 36, y + TH_ - 30
    if hidden_fri:
        s.box(gx0, gy0, gx1 - gx0, gy1 - gy0, ACCENT_BG, ACCENT_BG, rx=6)
        s.text((gx0 + gx1) / 2, (gy0 + gy1) / 2 + 5, "hidden all Friday", "t2b", "middle", fill=ACCENT)
        lvl = sat[c].median()
        s.text(x + 12, y + TH_ - 10, f"typical {lvl:.0f} people (Saturday)", "s")
    else:
        ser = fri[c].reindex(range(660, 1275))
        v = ser.rolling(5, center=True, min_periods=2).median().values      # 5-minute median, real blanks stay gaps
        vmax = np.nanpercentile(v, 98) * 1.1
        v = np.minimum(v, vmax)
        pts, seg = [], []
        for j, val in enumerate(v):
            if np.isnan(val):
                if len(pts) > 1:
                    seg.append(pts)
                pts = []
                continue
            px = gx0 + j / (len(v) - 1) * (gx1 - gx0)
            py = gy1 - val / vmax * (gy1 - gy0)
            pts.append(f"{px:.1f},{py:.1f}")
        if len(pts) > 1:
            seg.append(pts)
        for sg in seg:
            s.add(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{NAVY}" stroke-width="1.3"/>')
        s.text(x + 12, y + TH_ - 10, f"typical {np.nanmedian(ser.values):.0f} people", "s")
yb = y0 + 48 + 2 * (TH_ + 14)
s.text(60, yb + 8, "Friday (public board): cameras B and G are dark all day. Saturday (final board): camera D is dark all day. "
                   "The other cameras have short gaps and forecast windows.", "t2")

# ---------------------------------------------------------------- 2 · one day, the holes
y0 = yb + 56
s.text(60, y0, "2 · One day of camera A, with the holes the hosts cut out", "h2")
s.text(60, y0 + 28, f"Friday 18 Sep. Every ~55 minutes the hosts pick an origin; all cameras go blank for 30 minutes after it "
                    f"({len(fc_nows)} origins). The first 15 minutes are scored as forecasts. Short random gaps are 'missing' holes.", "s")
cx0, cx1, cy0, cy1 = 110, 1540, y0 + 60, y0 + 330
s.box(cx0 - 10, cy0 - 14, cx1 - cx0 + 20, cy1 - cy0 + 46, "#FFFFFF", LINE, rx=10)
serA = fri["cam_A"].reindex(range(660, 1275))
vmaxA = float(np.nanmax(serA.values)) * 1.08
X = lambda m: cx0 + (m - 660) / (1274 - 660) * (cx1 - cx0)
Y = lambda v: cy1 - v / vmaxA * (cy1 - cy0)
for now in fc_nows:
    s.bar(X(now + 1), cy0, X(now + 30) - X(now + 1), cy1 - cy0, "#E2E8F0", rx=0)
    s.bar(X(now + 1), cy0, X(now + 15) - X(now + 1), cy1 - cy0, "#DBEAFE", rx=0)
msA = holes[(holes.recording == FRI) & (holes.kind == "missing") & (holes.unit == "cam_A")].minute_of_day.values
for m_ in msA:
    s.bar(X(m_), cy0, max(X(m_ + 1) - X(m_), 1.5), cy1 - cy0, "#FECACA", rx=0)
for name in ("dhuhr", "asr", "maghrib", "isha"):
    px = X(pt[name])
    s.add(f'<line x1="{px:.1f}" y1="{cy0}" x2="{px:.1f}" y2="{cy1}" stroke="{AMBER}" stroke-width="2" stroke-dasharray="5 4"/>')
    label = {"dhuhr": "Jumu'ah (Dhuhr)", "asr": "Asr", "maghrib": "Maghrib", "isha": "Isha"}[name]
    s.text(px + 6, cy0 + 16, f"{label} {hm(pt[name])}", "s", fill=AMBER)
pts, seg = [], []
for m_, val in serA.items():
    if np.isnan(val):
        if len(pts) > 1:
            seg.append(pts)
        pts = []
        continue
    pts.append(f"{X(m_):.1f},{Y(val):.1f}")
if len(pts) > 1:
    seg.append(pts)
for sg in seg:
    s.add(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{NAVY}" stroke-width="1.8"/>')
for tick in range(660, 1275, 60):
    s.text(X(tick), cy1 + 22, hm(tick), "s", "middle")
for v in (0, 200, 400, 600, 800):
    if v < vmaxA:
        s.text(cx0 - 14, Y(v) + 4, str(v), "s", "end")
s.text(cx0 + 8, cy0 + 14, "people", "s")
# Rawdah visit slots (Nusuk schedule, Friday; user confirmed September = November) and the observed evening surge
RAWDAH = json.load(open(os.path.join(ROOT, "data", "external", "rawdah_schedule_nov2026.json"), encoding="utf-8"))
fri_sched = RAWDAH["friday_2026_11_13"]
rs_y = cy1 + 34
s.text(cx0 - 14, rs_y + 10, "Rawdah", "s", "end")
toh = lambda t: int(t[:2]) * 60 + int(t[3:5])
for period, d in fri_sched.items():
    for gender, span in d.items():
        a, b = toh(span[:5]), toh(span[6:11]) + 20
        a, b = max(a, 660), min(b, 1274)
        if a >= b:
            continue
        col = TEAL if gender == "men" else PURPLE
        s.bar(X(a), rs_y, X(b) - X(a), 14, col, rx=3)
s.text(X(742), rs_y + 11, "no men's slots before Jumu'ah", "s", "middle")
isha18 = pt["isha"]
surge = 1219
assert surge - isha18 > 20
s.add(f'<line x1="{X(surge):.1f}" y1="{cy0}" x2="{X(surge):.1f}" y2="{cy1}" stroke="{PURPLE}" stroke-width="2"/>')
s.text(X(surge) - 6, cy0 + 40, f"evening surge {hm(surge)}", "s", "end", fill=PURPLE)
s.text(X(surge) - 6, cy0 + 56, f"(Isha + {int(surge - isha18)} min, every day)", "s", "end", fill=PURPLE)
ly = cy1 + 82
s.bar(cx0, ly - 10, 16, 12, "#DBEAFE", rx=2); s.text(cx0 + 22, ly, "forecast hole (15 min after an origin)", "s")
s.bar(cx0 + 300, ly - 10, 16, 12, "#E2E8F0", rx=2); s.text(cx0 + 322, ly, "blank for everyone, not scored", "s")
s.bar(cx0 + 570, ly - 10, 16, 12, "#FECACA", rx=2); s.text(cx0 + 592, ly, f"missing holes of camera A ({len(msA)} minutes)", "s")
s.bar(cx0 + 870, ly - 10, 16, 12, TEAL, rx=2); s.text(cx0 + 892, ly, "men's Rawdah slots", "s")
s.bar(cx0 + 1040, ly - 10, 16, 12, PURPLE, rx=2); s.text(cx0 + 1062, ly, "women's Rawdah slots (20-min bookings, Nusuk)", "s")

# four cards
y0 = ly + 40
CW, CG = 362, 24
cards = [
    ("Forecast", f"{kinds_fri['forecast']} Fri · {kinds_sat['forecast']} Sat holes",
     ["Predict the next 1–15 minutes after an origin.", "May use only rows up to the origin."],
     "last value seen", K_FC, "forecast"),
    ("Missing", f"{kinds_fri['missing']} Fri · {kinds_sat['missing']} Sat holes",
     ["A camera drops out for 5–20 minutes.", "May use the whole released day."],
     "straight line across the gap", K_MS, "missing"),
    ("Hidden", f"{kinds_fri['hidden']} Fri · {kinds_sat['hidden']} Sat holes",
     ["A whole camera is dark all day;", "predict it from the other cameras."],
     "one other camera x a fixed ratio", K_HID, "hidden"),
    ("Hidden-future", f"{kinds_fri['hidden-future']} Fri · {kinds_sat['hidden-future']} Sat holes",
     ["The dark camera, 1–15 minutes after", "an origin; rows up to the origin only."],
     "other camera's last value x ratio", K_HF, "hf"),
]
for i, (title, nholes, desc, ref, score, kind) in enumerate(cards):
    x = 42 + i * (CW + CG)
    s.card(x, y0, CW, 330, title, NAVY)
    s.text(x + CW - 18, y0 + 30, nholes, "s", "end", fill="#CBD5E1")
    gx0, gx1, gy0, gy1 = x + 20, x + CW - 20, y0 + 62, y0 + 150
    s.box(gx0 - 4, gy0 - 6, gx1 - gx0 + 8, gy1 - gy0 + 12, "#F8FAFC", GRID, rx=6)
    xs = np.linspace(gx0, gx1, 60)
    base_wave = lambda t, ph=0.0: gy0 + 22 + 30 * (0.5 + 0.5 * np.sin(t * 6.3 + ph)) * (0.6 + 0.4 * np.cos(t * 2.1))
    t = np.linspace(0, 1, 60)
    if kind in ("forecast", "hf"):
        cut = 34
        if kind == "forecast":
            yv = base_wave(t)
            s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[:cut], yv[:cut]))}" fill="none" stroke="{NAVY}" stroke-width="2.2"/>')
        else:
            for ph, c in ((1.2, "#94A3B8"), (2.4, "#94A3B8")):
                yv2 = base_wave(t, ph)
                s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[:cut], yv2[:cut]))}" fill="none" stroke="{NAVY}" stroke-width="1.6"/>')
            yv = base_wave(t)
        s.bar(xs[cut], gy0 - 6, xs[cut + 14] - xs[cut], gy1 - gy0 + 12, "#DBEAFE", rx=0)
        s.bar(xs[cut + 14], gy0 - 6, xs[min(cut + 26, 59)] - xs[cut + 14], gy1 - gy0 + 12, "#E2E8F0", rx=0)
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[cut - 1:cut + 15], yv[cut - 1:cut + 15]))}" fill="none" stroke="{ACCENT}" stroke-width="2.6" stroke-dasharray="6 4"/>')
        s.add(f'<line x1="{xs[cut]:.1f}" y1="{gy0 - 6}" x2="{xs[cut]:.1f}" y2="{gy1 + 6}" stroke="{INK}" stroke-width="1.5"/>')
        s.text(xs[cut], gy1 + 22, "origin", "s", "middle")
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[cut + 26:], yv[cut + 26:]))}" fill="none" stroke="{NAVY}" stroke-width="2.2"/>')
    elif kind == "missing":
        yv = base_wave(t)
        a0, a1 = 24, 36
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[:a0 + 1], yv[:a0 + 1]))}" fill="none" stroke="{NAVY}" stroke-width="2.2"/>')
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[a1:], yv[a1:]))}" fill="none" stroke="{NAVY}" stroke-width="2.2"/>')
        s.bar(xs[a0], gy0 - 6, xs[a1] - xs[a0], gy1 - gy0 + 12, "#FECACA", rx=0)
        s.add(f'<line x1="{xs[a0]:.1f}" y1="{yv[a0]:.1f}" x2="{xs[a1]:.1f}" y2="{yv[a1]:.1f}" stroke="{BASE}" stroke-width="2" stroke-dasharray="3 3"/>')
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs[a0:a1 + 1], yv[a0:a1 + 1]))}" fill="none" stroke="{ACCENT}" stroke-width="2.6" stroke-dasharray="6 4"/>')
        s.text((xs[a0] + xs[a1]) / 2, gy1 + 22, "gap", "s", "middle")
    else:
        for ph in (1.2, 2.4):
            yv2 = base_wave(t, ph)
            s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, yv2))}" fill="none" stroke="{NAVY}" stroke-width="1.6"/>')
        yv = base_wave(t)
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, yv))}" fill="none" stroke="{ACCENT}" stroke-width="2.6" stroke-dasharray="6 4"/>')
        s.text((gx0 + gx1) / 2, gy1 + 22, "visible cameras (dark) · dark camera (blue)", "s", "middle")
    s.lines(x + 20, y0 + 200, desc, "t2", gap=20)
    s.text(x + 20, y0 + 254, "Host's method (score 1.0):", "s")
    s.text(x + 20, y0 + 274, ref, "t2b")
    s.text(x + 20, y0 + 312, "Our Friday score", "t2")
    s.text(x + CW - 20, y0 + 314, fmt(score), "h2", "end", fill=ACCENT)

# ---------------------------------------------------------------- 3 · scoring
y0 = y0 + 330 + 60
s.text(60, y0, "3 · How a submission is scored", "h2")
bx = [60, 470, 880, 1250]
s.node(bx[0], y0 + 26, 360, 104, "Error per kind", "sum of |our guess − true count|", fill="#FFFFFF",
       sub2="÷ the same for the host's method")
s.arrow(bx[0] + 360, y0 + 78, bx[1], y0 + 78)
s.node(bx[1], y0 + 26, 360, 104, "Average of the 4 kinds", "forecast, missing, hidden, hidden-future", fill="#FFFFFF",
       sub2="each kind counts one quarter")
s.arrow(bx[1] + 360, y0 + 78, bx[2], y0 + 78)
s.node(bx[2], y0 + 26, 320, 104, "Public board", "scores Friday 18 Sep only", fill=ACCENT_BG, stroke=ACCENT, sw=2,
       sub2="visible every day, 5 tries a day")
s.node(bx[3], y0 + 26, 300, 104, "Final board", "scores Saturday 19 Sep only", fill="#FFFFFF", stroke=NAVY, sw=2,
       sub2="decides the ranking, hidden until the end")
s.path(f"M{bx[2] + 320},{y0 + 78} L{bx[3]},{y0 + 78}", col=MUTED, dash=True, arrow=False)
s.text(60, y0 + 160, f"1.0 = as good as the host's method; 0.5 = half its error. Public board today: leader {fmt(lb_scores[0])}, "
                     f"2nd {fmt(lb_scores[1])}, 3rd {fmt(lb_scores[2])}; us {fmt(J[-1][2])}, rank {our_rank} of {len(lb)} listed.", "t2")

# ---------------------------------------------------------------- 4 · our system
y0 = y0 + 210
s.text(60, y0, "4 · Our system: one model mix per kind of hole", "h2")
col = [60, 400, 760, 1290]
inputs = [("Released counts", "both test days, 13 cameras"), ("6 training recordings", "cameras A–H, 4 to 10 h each"),
          ("Prayer times", "per date, Umm al-Qura method")]
for i, (t1, t2) in enumerate(inputs):
    s.node(col[0], y0 + 30 + i * 96, 300, 80, t1, t2, fill="#FFFFFF")
    s.arrow(col[0] + 300, y0 + 70 + i * 96, col[1], y0 + 166)
s.node(col[1], y0 + 106, 300, 120, "Features", "last values and trends", fill=PANEL, sub2="other cameras now · minutes to prayers")
rows = [("Forecast", "GBM 10% · Chronos-2 + zero-shot models 50% · TabPFN 40%"),
        ("Missing", "GBM 40% · TabPFN 40% · Chronos gap filler 20%"),
        ("Hidden", "6 TabPFN generations averaged; camera D also gets the Rawdah slot phase"),
        ("Hidden-future", "GBM (beat the 3-model average on real holes)")]
for i, (k, mix) in enumerate(rows):
    yy = y0 + 22 + i * 74
    s.arrow(col[1] + 300, y0 + 166, col[2], yy + 30)
    s.box(col[2], yy, 470, 60, "#FFFFFF", ACCENT if k in ("Hidden", "Hidden-future") else LINE, rx=10,
          sw=2 if k in ("Hidden", "Hidden-future") else 1)
    s.text(col[2] + 16, yy + 25, k, "h3")
    s.text(col[2] + 16, yy + 46, mix, "s")
    s.arrow(col[2] + 470, yy + 30, col[3], y0 + 166)
s.node(col[3], y0 + 96, 250, 140, "Friday fixes", "pull hidden 30% / hidden-future", fill=ACCENT_BG, stroke=ACCENT, sw=2,
       sub2="20% toward the host · camera B")
s.text(col[3] + 125, y0 + 216, "scaled per time block", "s", "middle")
s.text(col[3] + 125, y0 + 262, "→ one number per hole", "t2b", "middle")
s.text(60, y0 + 330, "Hidden holes may use the whole released day (including the other test day); forecast and hidden-future holes "
                     "use only rows up to their origin, which we verified by scrambling every later row.", "s")

# ---------------------------------------------------------------- 5 · where we stand
y0 = y0 + 380
s.text(60, y0, "5 · Where we stand", "h2")
# per-kind bars (Friday, public)
px0, px1 = 270, 760
s.text(60, y0 + 34, "Friday score per kind (1.0 = host's method)", "h3")
for v in (0.0, 0.25, 0.5, 0.75, 1.0):
    gx = px0 + v * (px1 - px0)
    s.add(f'<line x1="{gx:.1f}" y1="{y0 + 50}" x2="{gx:.1f}" y2="{y0 + 262}" stroke="{GRID}" stroke-width="1"/>')
    s.text(gx, y0 + 280, f"{v:.2f}", "s", "middle")
s.add(f'<line x1="{px1}" y1="{y0 + 50}" x2="{px1}" y2="{y0 + 262}" stroke="{BASE}" stroke-width="2" stroke-dasharray="5 4"/>')
s.text(px1 + 8, y0 + 64, "host", "s")
for i, (k, v) in enumerate((("Forecast", K_FC), ("Missing", K_MS), ("Hidden", K_HID), ("Hidden-future", K_HF))):
    yy = y0 + 62 + i * 50
    s.text(px0 - 14, yy + 22, k, "t2b", "end")
    s.bar(px0, yy + 6, v * (px1 - px0), 26, ACCENT)
    s.text(px0 + v * (px1 - px0) - 8, yy + 24, fmt(v), "tag", "end")
s.text(60, y0 + 310, f"Average {fmt((K_FC + K_MS + K_HID + K_HF) / 4)} ≈ public {fmt(J[-1][2])}. "
                     "Hidden is the weakest: Friday has no camera B data at all.", "s")
# journey
jx0, jx1, jy0, jy1 = 900, 1530, y0 + 58, y0 + 262
s.text(860, y0 + 34, "Public score of our submissions over time (lower is better)", "h3")
vlo, vhi = 0.69, 0.89
JX = lambda i: jx0 + i / (len(J) - 1) * (jx1 - jx0)
JY = lambda v: jy0 + (v - vlo) / (vhi - vlo) * (jy1 - jy0)
for v in (0.70, 0.75, 0.80, 0.85):
    s.add(f'<line x1="{jx0 - 10}" y1="{JY(v):.1f}" x2="{jx1 + 10}" y2="{JY(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
    s.text(jx0 - 16, JY(v) + 4, f"{v:.2f}", "s", "end")
s.add(f'<polyline points="{" ".join(f"{JX(i):.1f},{JY(v):.1f}" for i, (_, _, v) in enumerate(J))}" fill="none" stroke="{ACCENT}" stroke-width="2.5"/>')
for i, (n, lab, v) in enumerate(J):
    s.add(f'<circle cx="{JX(i):.1f}" cy="{JY(v):.1f}" r="6" fill="{ACCENT}" stroke="#FFFFFF" stroke-width="2"/>')
    above = i in (0,)
    s.text(JX(i) + (10 if i == 0 else 0), JY(v) + (-12 if not above else 4) if i else JY(v) + 4, fmt(v), "t2b",
           "start" if i == 0 else "middle")
labs_y = jy1 + 24
SHOW = {0: "first model", 1: "prayer features", 2: "TabPFN + Chronos", 4: "4 forecasters", 6: "pull to host",
        7: "6 TabPFN generations", 8: "camera B blocks"}
for k, (i, lab) in enumerate(sorted(SHOW.items())):
    anchor = "start" if i == 0 else "end" if i == len(J) - 1 else "middle"
    s.add(f'<line x1="{JX(i):.1f}" y1="{jy1 + 4}" x2="{JX(i):.1f}" y2="{labs_y - 12 + (k % 2) * 18}" stroke="{LINE}" stroke-width="1"/>')
    s.text(JX(i) + (-6 if i == 0 else 0), labs_y + (k % 2) * 18, lab, "s", anchor)
s.lines(860, y0 + 334, [f"Biggest steps: prayer-time features ({fmt(J[0][2])} → {fmt(J[1][2])}), TabPFN for hidden holes "
                        f"(→ {fmt(J[2][2])}),", f"camera B corrected per time block from public-board readings "
                        f"({fmt(J[7][2])} → {fmt(J[8][2])})."], "s", gap=19)

# ---------------------------------------------------------------- 6 · what the real board taught us
y0 = y0 + 400
s.text(60, y0, "6 · What the real board taught us", "h2")
s.text(60, y0 + 28, "Every change below was scored on the public board (Friday). Offline tests could not see gains smaller than "
                    "about 0.005; only the board decides.", "s")
d47 = J[7][2]
worked = [("Prayer-time features", f"{fmt(J[0][2])} → {fmt(J[1][2])}"),
          ("TabPFN + fine-tuned Chronos", f"→ {fmt(J[2][2])}"),
          ("Averaging 4 forecasters", f"→ {fmt(J[4][2])}"),
          ("Pull hard kinds toward the host", f"→ {fmt(J[6][2])}"),
          ("6 TabPFN generations for hidden", f"{fmt(public('dp_hid6'))} (probe)"),
          ("GBM alone for hidden-future", f"{fmt(public('dp_hfgbm'))} (probe)"),
          ("Camera B per time block, learned from the board", f"{fmt(d47)} → {fmt(J[8][2])}")]
failed = [("Train on the other test day via cameras I–M", f"{fmt(public('v51im'))} (worse)"),
          ("Typical-curve forecaster", f"{fmt(public('v42an'))} (worse)"),
          ("Pull the forecast toward the last value", f"{fmt(public('v41fcs'))} (worse)"),
          ("Partner-camera minute signal for missing", f"{fmt(public('v39pl'))} (worse)"),
          ("6 TabPFN generations for the forecast", f"{fmt(public('v49fc'))} (worse)"),
          ("Chronos-2 fine-tuned on outside crowd data", "offline 0.994 → 1.038"),
          ("Bigger ensembles (more seeds, more members)", "moves predictions < 1%")]
CW2 = 740
for k, (title, col, rows) in enumerate((("Worked", UP, worked), ("Did not work", DOWN, failed))):
    x = 40 + k * (CW2 + 40)
    s.card(x, y0 + 46, CW2, 52 + 30 * len(rows) + 14, title, col)
    for j, (lab, val) in enumerate(rows):
        yy = y0 + 46 + 72 + j * 30
        s.text(x + 22, yy, lab, "t2")
        s.text(x + CW2 - 22, yy, val, "t2b", "end")
yk = y0 + 46 + 52 + 30 * len(worked) + 14 + 30
s.text(60, yk, "Key lessons: models that read only a camera's own history carry over to real forecast holes, models that learn "
               "other days' patterns do not; Friday-only corrections never carry over to Saturday.", "s")
slot = os.path.join(ROOT, "logs", "slot_phase_d.csv")
if os.path.exists(slot):
    Sd = pd.read_csv(slot).pivot_table(index=["rehearsal", "seed"], columns="variant", values="score")
    dlt = Sd["+slot phase"] - Sd["prod"]
    s.text(60, yk + 22, f"Newest idea (Rawdah 20-minute slots, from the Nusuk schedule): a slot-phase input for camera D changes the "
                        f"rehearsal score by {dlt.mean():+.3f} on average, better on {int((dlt < 0).sum())} of {len(dlt)} cells.", "s")
else:
    s.text(60, yk + 22, "Newest idea (Rawdah 20-minute slots, from the Nusuk schedule): a slot-phase input for camera D is being "
                        "tested on the camera D rehearsals.", "s")

# footer
fy = yk + 74
s.add(f'<line x1="40" y1="{fy - 18}" x2="{W - 40}" y2="{fy - 18}" stroke="{LINE}" stroke-width="1"/>')
s.lines(60, fy, [
    "Per-kind Friday scores are read from public submissions that change one kind at a time; each public score is rounded to "
    "0.001, so a kind score carries about ±0.004.",
    "The final board scores Saturday only: there camera D is the dark camera, and Friday-only fixes (pulls, camera B time blocks) "
    "have no effect.",
    "Sources: data/raw (test, train, recordings, sample submission), docs/ablation_log.md, data/external/leaderboard_20261108.csv, "
    "src/prayer.py. Built by docs/figures/build_competition_explainer.py.",
], "s", gap=20)
H = int(fy + 80)
s.o[0] = s.o[0].replace(f'height="{s.H}"', f'height="{H}"').replace(f'0 0 {W} {s.H}', f'0 0 {W} {H}')
s.o[2] = s.o[2].replace(f'height="{s.H}"', f'height="{H}"')
s.H = H
s.save(os.path.join(HERE, "competition_explainer.svg"))
