"""Replica tests: a fully observed training day masked with the REAL test layout of the same weekday, so the
whole pipeline can be scored end to end on known answers before a change costs a Kaggle submission.

  A: 20260911_1100 (Fri) masked like 20260918_1100 -> 30-min blanks after the same 11 nows, cam_B + cam_G hidden
  B: 20260912_1100 (Sat) masked like 20260919_1100 -> same for its nows, cam_D hidden

Each replica is its own raw folder (data/replica/<A|B>/raw) holding one test recording. Its training data is
what the real setup would have: the other full train day (dense), the short train days, and the released rows
of BOTH real test days (with their blanks). Missing gaps copy the real layout (cams I-M, absent on train days,
are moved to a random visible camera at the same time) plus EXTRA test-like gaps to cut scoring noise.

  python scripts/make_replica.py [--extra 30] [--tags A B C ...]   (layouts: scripts/replica_layouts.py)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from common import TRAIN_CAMS  # noqa: E402  (RAW is not imported: always build from the real data)

REAL = ROOT / "data" / "raw"
PAIRS = {"A": ("20260911_1100", "20260918_1100"), "B": ("20260912_1100", "20260919_1100")}
HIDDEN = {"20260918_1100": ["cam_B", "cam_G"], "20260919_1100": ["cam_D"]}


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def real_gap_spans(te, L):
    """missing holes of the real layout as (cam, start, end) spans, merged across the footage's own gaps."""
    m = te[(te.recording == L) & (te.kind == "missing")].sort_values(["unit", "minute_of_day"])
    spans = []
    for c, g in m.groupby("unit"):
        mm = g.minute_of_day.values.astype(int)
        cut = np.r_[0, np.where(np.diff(mm) > 3)[0] + 1, len(mm)]
        spans += [(c, int(mm[a]), int(mm[b - 1])) for a, b in zip(cut[:-1], cut[1:])]
    return spans


def forecast_nows(layout, te, mins):
    """the `like` day's real forecast nows (+ shift); short pieces: every 55 min from first + 30. A now is kept
    only if its 30-minute blank fits inside the source recording."""
    last = int(mins[-1])
    if layout.short:
        ns = range(int(mins[0]) + 30, last - 29, 55)
    else:
        real = te[(te.recording == layout.like) & (te.kind == "forecast")].now_minute_of_day.unique()
        ns = [int(n) + layout.shift for n in real]
    return sorted(n for n in ns if n + 30 <= last)


def build(layout, extra=30, root=ROOT / "data" / "replica"):
    from replica_layouts import LAYOUTS
    R, L, tag = layout.source, layout.like, layout.tag
    idx = next((i for i, l in enumerate(LAYOUTS) if l.tag == tag), len(LAYOUTS))
    rng = np.random.default_rng(layout.seed + idx)
    tr = pd.read_csv(REAL / "train.csv")
    te = pd.read_csv(REAL / "test.csv")
    rec = pd.read_csv(REAL / "recordings.csv")
    truth = tr[tr.recording == R].pivot_table(index="minute_of_day", columns="unit", values="people")
    mins = truth.index.values
    day, wd = rec.set_index("recording").loc[R, ["day", "weekday"]]
    nows = forecast_nows(layout, te, mins)
    blank = np.zeros(len(mins), bool)
    for n in nows:
        blank |= (mins > n) & (mins <= n + 30)
    hid = []
    for c in layout.hidden:
        if c in truth.columns:
            hid.append(c)
        else:
            print(f"skip hidden {c}: not recorded on {R}")
    vis = [c for c in TRAIN_CAMS if c in truth.columns and c not in hid]
    rel = pd.DataFrame(~blank[:, None] & truth.notna().values, index=mins, columns=truth.columns)
    for c in hid:
        rel[c] = False

    # missing gaps: the real layout, then extra test-like ones (lengths drawn from the real spans)
    spans = real_gap_spans(te, L)
    lens = [e - s + 1 for (_, s, e) in real_gap_spans(te, PAIRS["A"][1]) + real_gap_spans(te, PAIRS["B"][1])]
    gaps = []

    def ok(c, s, e):
        i0, i1 = np.searchsorted(mins, s), np.searchsorted(mins, e)
        if i0 < 1 or i1 >= len(mins) - 1 or blank[i0 - 1:i1 + 2].any():
            return False
        return not any(g[0] == c and s - 40 < g[1] < e + 40 for g in gaps)

    for c, s, e in spans:
        cands = [c] if c in vis else []
        cands += list(rng.permutation([v for v in vis if v != c]))
        for v in cands:
            if ok(v, s, e):
                gaps.append((v, s, e))
                break
    n_real = len(gaps)
    if layout.short:
        extra = max(3, round(extra * len(mins) / 615))
    for _ in range(extra * 50):
        if len(gaps) >= n_real + extra:
            break
        Lg = int(rng.choice(lens))
        s = int(rng.integers(mins[2], mins[-2] - Lg))
        c = str(rng.choice(vis))
        if ok(c, s, s + Lg - 1):
            gaps.append((c, s, s + Lg - 1))
    for c, s, e in gaps:
        rel.loc[s:e, c] = False

    base = dict(recording=R, day=day, weekday=wd)
    rows = [dict(base, id=np.nan, unit=c, minute=hhmm(m), minute_of_day=m, people=truth.at[m, c],
                 kind=np.nan, now=np.nan, now_minute_of_day=np.nan, horizon=np.nan)
            for c in truth.columns for m in mins if rel.at[m, c]]
    holes = []

    def hole(c, m, kind, now=None):
        holes.append(dict(base, id=f"{R}_{c}_{hhmm(m).replace(':', '')}", unit=c, minute=hhmm(m), minute_of_day=m,
                          people=np.nan, kind=kind, now=hhmm(now) if now is not None else np.nan,
                          now_minute_of_day=now if now is not None else np.nan,
                          horizon=(m - now) if now is not None else np.nan, truth=truth.at[m, c]))
    for n in nows:
        for c in vis:
            if n in rel.index and all(m in truth.index and not np.isnan(truth.at[m, c]) for m in range(n + 1, n + 16)) and rel.at[n, c]:
                for m in range(n + 1, n + 16):
                    hole(c, m, "forecast", n)
        for c in hid:
            for m in range(n + 1, n + 16):
                hole(c, m, "hidden-future", n)
    for c in hid:
        for i, m in enumerate(mins):
            if not blank[i]:
                hole(c, m, "hidden")
    for c, s, e in gaps:
        for m in range(s, e + 1):
            hole(c, m, "missing")
    H = pd.DataFrame(holes)
    assert H.id.is_unique, "duplicate hole ids"

    out = Path(root) / tag / "raw"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "recording", "day", "weekday", "unit", "minute", "minute_of_day", "people", "kind", "now",
            "now_minute_of_day", "horizon"]
    test = pd.concat([pd.DataFrame(rows), H[cols]]).sort_values(["unit", "minute_of_day"])[cols]
    test.to_csv(out / "test.csv", index=False)
    H[["id", "recording", "unit", "kind", "minute_of_day", "now_minute_of_day", "truth"]].to_csv(out / "truth.csv", index=False)
    # training data: everything except R itself, with BOTH real test days' released rows as extra training days
    rel_te = te[te.id.isna()][["recording", "day", "weekday", "unit", "minute", "minute_of_day", "people"]]
    pd.concat([tr[tr.recording != R], rel_te]).to_csv(out / "train.csv", index=False)
    rc = rec.copy()
    rc["split"] = np.where(rc.recording == R, "test", "train")
    rc.to_csv(out / "recordings.csv", index=False)
    H[["id"]].assign(people=0.0).to_csv(out / "sample_submission.csv", index=False)
    print(f"replica {tag}: {R} masked like {L}; holes {H.kind.value_counts().to_dict()}; "
          f"gaps {n_real} real-layout + {len(gaps) - n_real} extra -> {out}")
    return out


if __name__ == "__main__":
    from replica_layouts import BY_TAG, LAYOUTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", type=int, default=30)
    ap.add_argument("--tags", nargs="*", help="default: every layout whose folder does not exist yet")
    a = ap.parse_args()
    tags = a.tags or [l.tag for l in LAYOUTS if not (ROOT / "data" / "replica" / l.tag / "raw").exists()]
    for t in tags:
        build(BY_TAG[t], a.extra)
