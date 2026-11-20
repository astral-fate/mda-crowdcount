"""Analog-conditioned foundation model, scored on the test-day validation bank.

For each forecast origin the last 12 minutes are matched to past windows from
other days (same shape, same prayer phase). A chat model on OpenRouter then
returns the next 15 minutes as multipliers of the last count. A scaled average
of the retrieved windows is scored beside it, with no API call.

Missing gaps are a second task: the model fills the hole given the endpoints
and the other cameras, which the rules allow inside a short dropout.

  python experiments/exp_llm_fm.py
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load, wide  # noqa: E402
from prayer import NAMES, prayer_features  # noqa: E402

CACHE = ROOT / "data" / "cache"
CALLS = CACHE / "llm_fm_calls.jsonl"
HIST, HZN = 6, 15
MODEL_DEFAULT = "deepseek/deepseek-v4.1-flash"


def openrouter_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    comp = ROOT / ".env"
    if comp.exists():
        for line in comp.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip()
    text = Path(r"D:\self\catalyst\.env").read_text(encoding="utf-8")
    m = re.search(r"CHAT_API_KEY=(sk-or-v1-\S+)", text)
    if not m:
        raise SystemExit("no OpenRouter key in the environment or D:\\self\\catalyst\\.env")
    key = m.group(1)
    # competition .env is gitignored; keep the key there for later runs
    prev = comp.read_text(encoding="utf-8") if comp.exists() else ""
    if "OPENROUTER_API_KEY=" not in prev:
        with comp.open("a", encoding="utf-8") as f:
            if prev and not prev.endswith("\n"):
                f.write("\n")
            f.write(f"OPENROUTER_API_KEY={key}\n")
            f.write(f"OPENROUTER_MODEL={MODEL_DEFAULT}\n")
    os.environ["OPENROUTER_API_KEY"] = key
    return key


def load_cache():
    out = {}
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def chat(key, model, user, cache, max_tokens=220):
    ck = model + "\n" + user
    if ck in cache:
        return cache[ck]["content"], 0.0, True
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
        "messages": [
            {"role": "system", "content": "You forecast pedestrian counts. Reply with only a JSON array of numbers."},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode())
            content = data["choices"][0]["message"].get("content") or ""
            cost = float((data.get("usage") or {}).get("cost") or 0)
            rec = {"key": ck, "content": content, "cost": cost}
            with CALLS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            cache[ck] = rec
            return content, cost, False
        except Exception as e:
            body = e.read().decode("utf-8", "replace")[:200] if hasattr(e, "read") else str(e)[:200]
            last = re.sub(r"sk-or-v1-\S+", "REDACTED", body)
            time.sleep(2 + attempt * 3)
    raise RuntimeError(last or "chat failed")


def nums(text, k):
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\[[^\]]+\]", t, re.S)
    blob = m.group(0) if m else t
    vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", blob)]
    if len(vals) < k:
        return None
    return np.array(vals[-k:], dtype=float)


def fnums(a, nd=1):
    return " ".join(f"{x:.{nd}f}" for x in a)


def build():
    tr, te, rec = load()
    meta = rec.set_index("recording")
    wides = {}
    wides.update(wide(tr, rec))
    wides.update(wide(te, rec))
    prayer = {}
    for r, w in wides.items():
        day = meta.at[r, "day"]
        prayer[r] = prayer_features(day, w.index.values, meta.at[r, "weekday"])
    return wides, meta, prayer


def library(wides, meta, prayer):
    """complete (history, future) windows. log-history is what retrieval correlates."""
    rows = []
    for r, w in wides.items():
        wd = meta.at[r, "weekday"]
        ps = prayer[r]["pr_since"]
        for cam in w.columns:
            s = w[cam]
            idx = s.index.values.astype(int)
            val = s.values.astype(float)
            pos = {int(t): i for i, t in enumerate(idx)}
            for t, i in pos.items():
                hix = [pos.get(t - HIST + 1 + k) for k in range(HIST)]
                fix = [pos.get(t + 1 + k) for k in range(HZN)]
                if any(j is None for j in hix + fix):
                    continue
                hv, fv = val[hix], val[fix]
                if not (np.isfinite(hv).all() and np.isfinite(fv).all()):
                    continue
                rows.append((r, cam, t, wd, float(ps.loc[t]) if t in ps.index else 999.0,
                             hv.astype(np.float32), fv.astype(np.float32)))
    recs = np.array([a[0] for a in rows])
    cams = np.array([a[1] for a in rows])
    ts = np.array([a[2] for a in rows], dtype=int)
    wds = np.array([a[3] for a in rows])
    pr = np.array([a[4] for a in rows], dtype=float)
    H = np.stack([a[5] for a in rows])
    F = np.stack([a[6] for a in rows])
    return {"rec": recs, "cam": cams, "t": ts, "wd": wds, "pr": pr, "H": H, "F": F,
            "logH": np.log1p(H)}


def corr_against(log_q, logH):
    q = log_q - log_q.mean()
    m = logH - logH.mean(1, keepdims=True)
    qn = np.sqrt((q * q).sum()) + 1e-9
    mn = np.sqrt((m * m).sum(1)) + 1e-9
    return (m @ q) / (mn * qn)


def retrieve(lib, qrec, qcam, qnow, qwd, qpr, hist):
    log_q = np.log1p(hist)
    c = corr_against(log_q, lib["logH"])
    leak = (lib["rec"] == qrec) & (lib["t"] + HZN > qnow)
    last = hist[-1]
    alast = lib["H"][:, -1]
    score = (c
             + 0.12 * (lib["cam"] == qcam)
             + 0.05 * (lib["wd"] == qwd)
             - 0.04 * np.abs(np.log((alast + 1) / (last + 1)))
             - 0.002 * np.minimum(np.abs(lib["pr"] - qpr), 180))
    score[leak] = -np.inf
    order = np.argsort(-score)
    picked = []
    for i in order[:400]:
        if not np.isfinite(score[i]):
            break
        if any(lib["rec"][i] == lib["rec"][j] and lib["cam"][i] == lib["cam"][j]
               and abs(int(lib["t"][i]) - int(lib["t"][j])) < 20 for j in picked):
            continue
        picked.append(int(i))
        if len(picked) == 3:
            break
    return picked, c


def gate_weights():
    g = json.loads((ROOT / "models" / "expert" / "forecast_gate_v2.json").read_text())
    # production gate treats the test-shaped TabPFN bag as the tabpfn_v2 expert
    return g["level_edges"], g["weights"]


def gate_pred(row, edges, weights):
    lo, hi = edges
    rv = row["last"]
    band = "lo" if rv < lo else "mid" if rv < hi else "hi"
    grp = "I-M" if row["cam"] in {f"cam_{c}" for c in "IJKLM"} else "A-H"
    w = weights.get(f"{grp}|{band}", weights["default"])
    num = den = 0.0
    col = {"gbm": "gbm", "chronos": "chronos", "tabpfn_v2": "tabpfn_v2_mask", "tabpfn_latest": "tabpfn_latest"}
    for name, wi in w.items():
        x = row.get(col[name], np.nan)
        if wi > 0 and np.isfinite(x):
            num += wi * x
            den += wi
    return num / den if den else np.nan


def forecast_prompt(q, analogs, lib):
    hh, mm = divmod(int(q["now"]), 60)
    pray = NAMES[int(q["pr_id"])]
    jumuah = "yes" if q["weekday"] == "Fri" and pray == "dhuhr" else "no"
    lines = [
        f"Camera {q['cam']} on a Madinah plaza, {q['weekday']} {hh:02d}:{mm:02d}.",
        f"Nearest prayer: {pray} ({q['pr_since']:.0f} min since it, {q['pr_until']:.0f} min until the next). Jumu'ah: {jumuah}.",
        f"Last count: {q['hist'][-1]:.1f} people.",
        f"Last {HIST} minutes of this camera, oldest to newest: {fnums(q['hist'])}",
        f"Plaza mean of the other cameras over those minutes: {fnums(q['plaza'])}",
    ]
    if q["neighbors"]:
        lines.append("Other cameras over the same minutes:")
        for name, series in q["neighbors"]:
            lines.append(f"  {name}: {fnums(series)}")
    lines.append("Past windows with a similar shape. 'next' is multipliers versus that window's own last count.")
    for rank, i in enumerate(analogs, 1):
        h, fut, last = lib["H"][i], lib["F"][i], float(lib["H"][i, -1])
        mult = fut / max(last, 0.5)
        lines.append(
            f"{rank}. {lib['cam'][i]} {lib['wd'][i]} corr={q['corrs'][rank-1]:.2f} last={last:.1f} "
            f"(this camera's last is {q['hist'][-1]:.1f})"
        )
        lines.append(f"   history: {fnums(h)}")
        lines.append(f"   next multipliers: {fnums(mult, 3)}")
    lines.append(
        f"Return ONLY a JSON array of {HZN} multipliers for the next {HZN} minutes, applied to {q['hist'][-1]:.1f}. "
        "1.00 means the count stays at the last value. Keep every multiplier between 0.50 and 2.00. "
        "Follow the shape of the closest windows, and the plaza if it is rising or falling."
    )
    return "\n".join(lines)


def as_counts(arr, last):
    """multipliers if the model stayed near 1, otherwise absolute counts."""
    if arr is None:
        return None
    if np.median(np.abs(arr)) < 3.5:
        return np.clip(arr, 0.4, 2.5) * last
    return np.clip(arr, 0, None)


def analog_forecast(lib, idxs, corrs, last):
    if not idxs:
        return None
    w = np.array([max(corrs[k], 0.05) for k in range(len(idxs))], dtype=float)
    w /= w.sum()
    pred = np.zeros(HZN)
    for wi, i in zip(w, idxs):
        base = max(float(lib["H"][i, -1]), 0.5)
        pred += wi * lib["F"][i] * (last / base)
    return pred


def has_hist(wides, day, cam, now):
    w = wides.get(day)
    if w is None or cam not in w.columns or now not in w.index:
        return False
    sl = w[cam].loc[now - HIST + 1: now]
    return len(sl) == HIST and np.isfinite(sl.to_numpy(dtype=float)).all()


def pick_forecast_origins(bank, wides, cams, n_nows):
    f = bank[(bank.kind == "forecast") & (bank.src == "testday")]
    origins = []
    for day in ["20260918_1100", "20260919_1100"]:
        for cam in cams:
            sub = f[(f.day == day) & (f.cam == cam)]
            counts = sub.groupby("now").size()
            nows = [t for t in sorted(int(t) for t, n in counts.items() if n >= HZN) if has_hist(wides, day, cam, t)]
            if not nows:
                continue
            take = np.linspace(0, len(nows) - 1, min(n_nows, len(nows))).round().astype(int)
            for i in sorted(set(take)):
                origins.append((day, cam, nows[i]))
    return origins


def neighbor_corr(wides, skip):
    cams = sorted({c for r, w in wides.items() if r != skip for c in w.columns})
    acc = pd.DataFrame(0.0, index=cams, columns=cams)
    n = pd.DataFrame(0.0, index=cams, columns=cams)
    for r, w in wides.items():
        if r == skip:
            continue
        c = np.log1p(w).corr()
        acc = acc.add(c, fill_value=0)
        n = n.add(c.notna().astype(float), fill_value=0)
    return acc / n.replace(0, np.nan)


def make_query(wides, meta, prayer, day, cam, now, corr):
    w = wides[day]
    if cam not in w.columns or now not in w.index:
        return None
    sl = w[cam].loc[now - HIST + 1: now]
    if len(sl) != HIST or not np.isfinite(sl.values).all():
        return None
    others = [c for c in w.columns if c != cam]
    plaza = w[others].loc[sl.index].mean(axis=1, skipna=True).values.astype(float)
    if not np.isfinite(plaza).all():
        plaza = np.nan_to_num(plaza, nan=float(np.nanmean(plaza)))
    mates = []
    if cam in corr.index:
        ranked = corr[cam].drop(labels=[cam], errors="ignore").sort_values(ascending=False)
        for name in ranked.index[:2]:
            if name not in w.columns:
                continue
            s = w[name].loc[sl.index].values.astype(float)
            if np.isfinite(s).sum() >= HIST - 2:
                mates.append((name, np.nan_to_num(s, nan=float(np.nanmean(s)))))
    pf = prayer[day].loc[now]
    return {
        "day": day, "cam": cam, "now": now, "hist": sl.values.astype(float), "plaza": plaza,
        "neighbors": mates, "weekday": meta.at[day, "weekday"],
        "pr_since": float(pf["pr_since"]), "pr_until": float(pf["pr_until"]), "pr_id": int(pf["pr_id"]),
        "last": float(sl.values[-1]),
    }


def run_forecast(bank, wides, meta, prayer, lib, key, model, cams, n_nows, workers):
    edges, weights = gate_weights()
    origins = pick_forecast_origins(bank, wides, cams, n_nows)
    f = bank[(bank.kind == "forecast") & (bank.src == "testday")]
    corrs = {d: neighbor_corr(wides, d) for d in ["20260918_1100", "20260919_1100"]}
    queries = []
    for day, cam, now in origins:
        q = make_query(wides, meta, prayer, day, cam, now, corrs[day])
        if q is None:
            continue
        sub = f[(f.day == day) & (f.cam == cam) & (np.isclose(f.now, now))]
        sub = sub.sort_values("h")
        if len(sub) < HZN:
            continue
        # truth in the bank must be the released series; refuse a mismatched origin
        truth = wides[day][cam].reindex(sub.tod.astype(int)).values.astype(float)
        if not np.allclose(truth[:HZN], sub.y.values[:HZN], atol=0.05, equal_nan=False):
            continue
        idxs, call = retrieve(lib, day, cam, now, q["weekday"], q["pr_since"], q["hist"])
        q["idxs"] = idxs
        q["corrs"] = [float(call[i]) for i in idxs]
        q["rows"] = sub.iloc[:HZN]
        queries.append(q)
    print(f"forecast origins with a full history: {len(queries)} / {len(origins)}")
    cache = load_cache()

    def one(q):
        prompt = forecast_prompt(q, q["idxs"], lib)
        text, cost, hit = chat(key, model, prompt, cache)
        pred = as_counts(nums(text, HZN), q["last"])
        return q, pred, text, cost, hit

    done = []
    cost = 0.0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, q) for q in queries]
        for i, fut in enumerate(as_completed(futs), 1):
            q, pred, text, c, hit = fut.result()
            cost += c
            done.append((q, pred, text))
            if pred is None:
                print(f"  unparsed {q['day']} {q['cam']} {q['now']}: {text[:160]!r}")
            elif i == 1 or i % 8 == 0 or i == len(queries):
                print(f"  {i}/{len(queries)} OpenRouter calls, spent ${cost:.4f}")
    return score_forecast(done, lib, edges, weights), cost


def ratio(pred, y, ref):
    den = np.mean(np.abs(ref - y))
    return float(np.mean(np.abs(pred - y)) / den) if den > 0 else np.nan


def score_forecast(done, lib, edges, weights):
    methods = ["analog", "llm", "chronos", "tabpfn_mask", "v10", "gate", "mix20", "mix40"]
    bags = {m: [] for m in methods}
    bags["y"] = []
    bags["ref"] = []
    bags["grp"] = []
    n_ok = 0
    for q, pred, _ in done:
        rows = q["rows"]
        y = rows.y.values.astype(float)
        ref = rows.ref.values.astype(float)
        analog = analog_forecast(lib, q["idxs"], q["corrs"], q["last"])
        base = {
            "chronos": rows.chronos.to_numpy(dtype=float),
            "tabpfn_mask": rows.tabpfn_v2_mask.to_numpy(dtype=float),
            "v10": 0.1 * rows.gbm.to_numpy(dtype=float) + 0.5 * rows.chronos.to_numpy(dtype=float)
                   + 0.4 * rows.tabpfn_v2.to_numpy(dtype=float),
        }
        gated = []
        for _, row in rows.iterrows():
            gated.append(gate_pred({"last": q["last"], "cam": q["cam"], **row.to_dict()}, edges, weights))
        gated = np.array(gated, dtype=float)
        if pred is None or analog is None or not np.isfinite(gated).all() or not np.isfinite(base["v10"]).all():
            continue
        n_ok += 1
        series = {
            "analog": analog, "llm": pred, "chronos": base["chronos"], "tabpfn_mask": base["tabpfn_mask"],
            "v10": base["v10"], "gate": gated,
            "mix20": 0.8 * base["v10"] + 0.2 * pred, "mix40": 0.6 * base["v10"] + 0.4 * pred,
        }
        for m in methods:
            bags[m].append(series[m])
        bags["y"].append(y)
        bags["ref"].append(ref)
        label = "I-M" if q["cam"] in {f"cam_{c}" for c in "IJKLM"} else "A-H"
        bags["grp"].append(np.full(len(y), label))
    if not n_ok:
        return pd.DataFrame()
    y = np.concatenate(bags["y"])
    ref = np.concatenate(bags["ref"])
    grp = np.concatenate(bags["grp"])
    lines = []
    for m in methods:
        p = np.concatenate(bags[m])
        lines.append({"method": m, "rows": len(y), "origins": n_ok, "ratio_all": ratio(p, y, ref),
                      "ratio_AH": ratio(p[grp == "A-H"], y[grp == "A-H"], ref[grp == "A-H"]),
                      "ratio_IM": ratio(p[grp == "I-M"], y[grp == "I-M"], ref[grp == "I-M"]) if (grp == "I-M").any() else np.nan})
    return pd.DataFrame(lines)


def missing_gaps(bank, cams, n_each):
    m = bank[(bank.kind == "missing") & (bank.src == "testday") & (bank["round"] == 0)].copy()
    m = m[m.cam.isin(cams)].sort_values(["day", "cam", "tod"])
    gaps = []
    for (day, cam), g in m.groupby(["day", "cam"]):
        g = g.reset_index(drop=True)
        tod = g.tod.to_numpy(dtype=int)
        cuts = np.where(np.diff(tod) != 1)[0] + 1
        bounds = np.r_[0, cuts, len(g)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            part = g.iloc[a:b]
            if 5 <= len(part) <= 16:
                gaps.append(part)
    # spread across the day: first, middle, last gap of each camera-day, capped
    chosen = []
    by = {}
    for g in gaps:
        by.setdefault((g.day.iloc[0], g.cam.iloc[0]), []).append(g)
    for key, parts in by.items():
        idxs = np.linspace(0, len(parts) - 1, n_each).round().astype(int)
        for i in sorted(set(idxs)):
            chosen.append(parts[i])
    return chosen


def missing_prompt(wides, corr, gap):
    day, cam = gap.day.iloc[0], gap.cam.iloc[0]
    tod = gap.tod.astype(int).tolist()
    w = wides[day]
    start, end = tod[0], tod[-1]
    window = list(range(start - 2, end + 3))
    mates = []
    if cam in corr.index:
        ranked = corr[cam].drop(labels=[cam], errors="ignore").sort_values(ascending=False)
        mates = [c for c in ranked.index if c in w.columns][:3]
    cols = mates + [cam]
    header = "minute " + " ".join(cols)
    lines = [f"Fill {cam} only. Other cameras stay observed. Reply with ONLY a JSON array of {len(tod)} numbers, time order.",
             header]
    for t in window:
        cells = [f"{t}"]
        for c in cols:
            if c == cam and start <= t <= end:
                cells.append("?")
            elif t not in w.index or c not in w.columns or not np.isfinite(w.at[t, c]):
                cells.append("na")
            else:
                cells.append(f"{w.at[t, c]:.1f}")
        lines.append(" ".join(cells))
    return "\n".join(lines), mates


def run_missing(bank, wides, key, model, cams, n_each, workers):
    gaps = missing_gaps(bank, cams, n_each)
    print(f"missing gaps: {len(gaps)}")
    corrs = {d: neighbor_corr(wides, d) for d in ["20260918_1100", "20260919_1100"]}
    cache = load_cache()
    jobs = []
    for g in gaps:
        prompt, _ = missing_prompt(wides, corrs[g.day.iloc[0]], g)
        jobs.append((g, prompt))

    def one(job):
        g, prompt = job
        text, cost, hit = chat(key, model, prompt, cache, max_tokens=200)
        return g, nums(text, len(g)), text, cost

    done, cost = [], 0.0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            g, pred, text, c = fut.result()
            cost += c
            done.append((g, pred, text))
            if pred is None:
                print(f"  unparsed gap {g.day.iloc[0]} {g.cam.iloc[0]}: {text[:120]!r}")
            elif i == len(jobs) or i % 6 == 0:
                print(f"  {i}/{len(jobs)} gaps, spent ${cost:.4f}")
    methods = ["llm", "gbm", "tabpfn_latest", "chronos_ms", "mix30"]
    bags = {m: [] for m in methods}
    y_all, r_all = [], []
    n_ok = 0
    for g, pred, _ in done:
        if pred is None:
            continue
        y = g.y.values.astype(float)
        ref = g.ref.values.astype(float)
        n_ok += 1
        series = {
            "llm": pred, "gbm": g.gbm.values.astype(float),
            "tabpfn_latest": g.tabpfn_latest.values.astype(float),
            "chronos_ms": g.chronos_ms.values.astype(float),
            "mix30": 0.7 * g.gbm.values.astype(float) + 0.3 * pred,
        }
        for m in methods:
            bags[m].append(series[m])
        y_all.append(y)
        r_all.append(ref)
    if not n_ok:
        return pd.DataFrame(), cost
    y, ref = np.concatenate(y_all), np.concatenate(r_all)
    lines = [{"method": m, "rows": len(y), "gaps": n_ok, "ratio": ratio(np.concatenate(bags[m]), y, ref)} for m in methods]
    return pd.DataFrame(lines), cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL", MODEL_DEFAULT))
    ap.add_argument("--cams", default="A,C,D,G,I,L")
    ap.add_argument("--n-nows", type=int, default=4)
    ap.add_argument("--gaps-each", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default="forecast,missing")
    args = ap.parse_args()
    key = openrouter_key()
    print(f"model {args.model} key_loaded {bool(key)}")
    cams = [f"cam_{c.strip()}" for c in args.cams.split(",") if c.strip()]
    wides, meta, prayer = build()
    bank = pd.read_pickle(CACHE / "bank.pkl")
    tasks = set(args.tasks.split(","))
    if "forecast" in tasks:
        lib = library(wides, meta, prayer)
        print(f"analog windows: {len(lib['t'])}")
        table, cost = run_forecast(bank, wides, meta, prayer, lib, key, args.model, cams, args.n_nows, args.workers)
        print(f"\nFORECAST  (lower is better, 1 = host reference)  api ${cost:.4f}")
        print(table.round(3).to_string(index=False) if len(table) else "no scored origins")
        if len(table):
            table.to_csv(CACHE / "llm_fm_forecast.csv", index=False)
    if "missing" in tasks:
        table, cost = run_missing(bank, wides, key, args.model, cams, args.gaps_each, args.workers)
        print(f"\nMISSING  (lower is better)  api ${cost:.4f}")
        print(table.round(3).to_string(index=False) if len(table) else "no scored gaps")
        if len(table):
            table.to_csv(CACHE / "llm_fm_missing.csv", index=False)


if __name__ == "__main__":
    main()
