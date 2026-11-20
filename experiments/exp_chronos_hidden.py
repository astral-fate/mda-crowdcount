"""Chronos-2 covariate in-context regression ACROSS DAYS as a hidden-hole expert (modal_app/chronos_hidden.py).

For held-out day d and hidden camera c: ONE long context = c on the other days where c is visible (dense train days +
other days' released tables, time order, day d never included), each with day d's visible cameras + prayer features
(pr_since / pr_until / pr_near) as covariates; the future = day d's visible cameras + prayer features as KNOWN future
covariates. Day d's hidden-camera values are never used.

  eval days (validation bank, cams B/G/D):  20260911_1100 / 20260912_1100  replica A / B released tables
                                            20260918_1100 / 20260919_1100  test-day folds (hid D / hid B+G)
  test: 20260918_1100 hides B, G; 20260919_1100 hides D (released rows of data/raw/test.csv)

  python experiments/exp_chronos_hidden.py build   -> data/cache/chronos_hidden_payload.pkl
  python experiments/exp_chronos_hidden.py run     -> Modal -> data/cache/chronos_hidden_pred.pkl
  python experiments/exp_chronos_hidden.py eval [variant]  -> standalone + LODO blend tables,
                                            data/cache/chronos_hidden_rows.pkl (+ chronos_hidden_test.csv if it passes)
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from common import load, wide  # noqa: E402
from prayer import prayer_features  # noqa: E402

CACHE = ROOT / "data" / "cache"
PAY, PRED = CACHE / "chronos_hidden_payload.pkl", CACHE / "chronos_hidden_pred.pkl"
DAYS = ["20260911_1100", "20260912_1100", "20260918_1100", "20260919_1100"]
AH = [f"cam_{c}" for c in "ABCDEFGH"]
PR = ["pr_since", "pr_until", "pr_near"]
SCEN = [("ev", "20260911_1100", ("cam_B", "cam_G")), ("ev", "20260912_1100", ("cam_D",)),
        ("ev", "20260918_1100", ("cam_D",)), ("ev", "20260919_1100", ("cam_B", "cam_G")),
        ("te", "20260918_1100", ("cam_B", "cam_G")), ("te", "20260919_1100", ("cam_D",))]
BASE = dict(days="all", cov="nan_ok", log=False, interp=False, mask=False, tod=False, prayer=True, win=0, prefix=False,
            order="time")
VARIANTS = {
    "base": {},
    "strict": dict(cov="strict"),
    "long": dict(days="long"),
    "log": dict(log=True),
    "interp": dict(interp=True),
    "mask": dict(mask=True),
    "tod": dict(tod=True),
    "noprayer": dict(prayer=False),
    "wd_last": dict(order="weekday"),
    "win128p": dict(win=128, prefix=True),
    "win128": dict(win=128),
    "log_interp": dict(log=True, interp=True),
    "log_tod": dict(log=True, tod=True),
}


def tables():
    tr, te, rec = load()
    dense = wide(tr, rec)
    rel = wide(te[te.id.isna()], rec)
    rep = {}
    for tag, d in (("A", "20260911_1100"), ("B", "20260912_1100")):
        raw = ROOT / "data" / "replica" / tag / "raw"
        rte, rrec = pd.read_csv(raw / "test.csv"), pd.read_csv(raw / "recordings.csv")
        (R, W), = wide(rte[rte.id.isna()], rrec).items()
        assert R == d
        rep[d] = W
    info = rec.set_index("recording")[["day", "weekday"]].to_dict("index")
    return dense, rel, rep, info, te


def visible(tag, d, targets, rel, rep):
    """day d's released table without the scenario's hidden cameras (never contains a target's values)."""
    W = rep[d] if (tag == "ev" and d in rep) else rel[d]
    return W.drop(columns=[c for c in targets if c in W.columns])


def sources(d, c, dense, rel):
    """(recording, table) of every OTHER day where camera c is visible: dense train days + released test tables."""
    out = [(r, W) for r, W in dense.items() if r != d] + [(r, W) for r, W in rel.items() if r != d]
    return sorted([(r, W) for r, W in out if c in W.columns and W[c].notna().sum() >= 30], key=lambda x: x[0])


def frame(W, r, info, cams, c, v, Wd=None):
    """one day's block: target c, covariate cams, prayer (+tod); NaN for cameras absent on that day."""
    idx = W.index.values
    f = pd.DataFrame(index=idx)
    f["y"] = W[c].values if c is not None and c in W.columns else np.nan
    for k in cams:
        s = W[k] if k in W.columns else pd.Series(np.nan, index=W.index)
        if v["mask"] and Wd is not None and k in Wd.columns:  # context covariates get day d's release pattern by tod
            pat = Wd[k].reindex(idx)
            inside = np.isin(idx, Wd.index.values)
            s = s.where(~(inside & pat.isna().values))
        if v["interp"]:
            s = s.interpolate(limit_area="inside").ffill().bfill()
        f[k] = s.values
    if v["prayer"]:
        pf = prayer_features(info[r]["day"], idx, info[r]["weekday"])
        for k in PR:
            f[k] = pf[k].values
    if v["tod"]:
        f["tod"] = idx / 1440.0
    if v["log"]:
        for k in ["y"] + cams:
            f[k] = np.log1p(f[k].clip(lower=0))
    return f.astype("float32")


def tasks_for(name, v, tag, d, targets, dense, rel, rep, info):
    Wd = visible(tag, d, targets, rel, rep)
    out = []
    for c in targets:
        src = sources(d, c, dense, rel)
        if v["days"] == "long":
            src = [(r, W) for r, W in src if len(W) >= 600]
        if v["order"] == "weekday":  # same weekday as day d last, otherwise time order
            src = sorted(src, key=lambda x: (info[x[0]]["weekday"] == info[d]["weekday"], x[0]))
        cams = [k for k in Wd.columns if k in AH and Wd[k].notna().sum() >= 30]
        if v["cov"] == "strict":
            cams = [k for k in cams if all(k in W.columns and W[k].notna().sum() >= 30 for _, W in src)]
        ctx = pd.concat([frame(W, r, info, cams, c, v, Wd) for r, W in src], ignore_index=True)
        fut = frame(Wd, d, info, cams, None, v)
        covs = [k for k in ctx.columns if k != "y"]
        n = len(fut)
        wins = [(0, n)] if not v["win"] else [(s, min(n, s + v["win"])) for s in range(0, n, v["win"])]
        for s, e in wins:
            if v["prefix"] and s > 0:  # day d's earlier minutes: covariates known, target unknown (NaN)
                pre = fut.iloc[:s].copy()
                cx = pd.concat([ctx, pre], ignore_index=True)
            else:
                cx = ctx
            out.append(dict(key=(name, tag, d, c, s), L=e - s, target=cx["y"].values,
                            past_covariates={k: cx[k].values for k in covs},
                            future_covariates={k: fut[k].values[s:e] for k in covs}))
    return out


def build():
    dense, rel, rep, info, _ = tables()
    tasks = []
    for name, ov in VARIANTS.items():
        v = {**BASE, **ov}
        for tag, d, targets in SCEN:
            tasks += tasks_for(name, v, tag, d, targets, dense, rel, rep, info)
    pickle.dump(tasks, open(PAY, "wb"))
    t0 = [t for t in tasks if t["key"][0] == "base"]
    for t in t0:
        print(t["key"], "ctx", len(t["target"]), "L", t["L"], "covs", sorted(t["past_covariates"]))
    print(len(tasks), "tasks ->", PAY)


def run():
    subprocess.run([sys.executable, "-m", "modal", "run", "modal_app/chronos_hidden.py::main", "--payload", str(PAY),
                    "--out", str(PRED)], cwd=ROOT, check=True)


def series(pred, dense, rel, rep, info):
    """{(variant, tag, day, cam): Series over day d's minutes} from the window predictions (median)."""
    out = {}
    for (name, tag, d, c, s), r in pred.items():
        v = {**BASE, **VARIANTS[name]} if name in VARIANTS else FTV
        targets = next(t for tg, dd, t in SCEN if tg == tag and dd == d)
        idx = visible(tag, d, targets, rel, rep).index.values
        q = r["q"][:, 1]
        if v["log"]:
            q = np.expm1(q)
        k = (name, tag, d, c)
        if k not in out:
            out[k] = pd.Series(np.nan, index=idx)
        out[k].iloc[s:s + len(q)] = np.clip(q, 0, None)
    return out


# ------------------------------------------------------------------ fine-tuned variant (modal_app/chronos_hidden.py::ft)
# One model per held-out day f, fine-tuned on pseudo-tasks shaped exactly like inference, built only from days != f:
# a pseudo-hidden camera c on a pseudo-day r, context = c on the other days (never f, never r) with covariates,
# then r's earlier minutes with the target masked (covariates known), then a 128-min window of r to predict.
# Dense pseudo-days get a real test-day release pattern on their covariates (released tables are ~46% sparse).
FT_PAY, FT_PRED = CACHE / "chronos_hidden_ft_payload.pkl", CACHE / "chronos_hidden_ft_pred.pkl"
CTX, PW = 2048, 128
STARTS = [0, 128, 256, 384, 487]  # 615-min day in five 128-min windows (last one aligned to the end)
FTV = {**BASE, "log": True, "interp": True, "win": PW, "prefix": True}
FT_RUNS = {"ft_ens": ["hid_v1", "hid_v1s1", "hid_v1s2"],     # windowed (128-min windows + masked prefix), seeds 0/1/2
           "ftf_ens": ["hidf1", "hidf1s1", "hidf1s2"]}        # full-day (615 min at once), seeds 0/1/2


def fix_len(f, n):
    """last n rows; left-padded with NaN when shorter (one fixed length -> one fixed training window)."""
    if len(f) >= n:
        return f.iloc[-n:].reset_index(drop=True)
    pad = pd.DataFrame(np.nan, index=range(n - len(f)), columns=f.columns).astype("float32")
    return pd.concat([pad, f], ignore_index=True)


def context(c, cams, excl, days, info, v):
    src = sorted([(r, W) for r, W in days.items() if r not in excl and c in W.columns and W[c].notna().sum() >= 30],
                 key=lambda x: x[0])
    return pd.concat([frame(W, r, info, cams, c, v) for r, W in src], ignore_index=True)


KMAX = 7  # fit() needs one covariate key set: cameras -> slots o1..o7 (NaN-padded)


def slots(ctx, cams):
    """covariate cameras ranked by correlation with the target on the CONTEXT days only (never day d's target)."""
    r = {k: ctx["y"].corr(ctx[k]) for k in cams}
    return sorted(cams, key=lambda k: -(r[k] if np.isfinite(r[k]) else -9))


def to_slots(f, order):
    out = pd.DataFrame({"y": f["y"].values})
    for j in range(KMAX):
        out[f"o{j + 1}"] = f[order[j]].values if j < len(order) else np.float32(np.nan)
    for k in f.columns:
        if k != "y" and k not in order:
            out[k] = f[k].values
    return out.astype("float32")


def ft_items(f, n, rng, dense, rel, info, pats, pw=PW):
    days = {r: W for r, W in {**dense, **rel}.items() if r != f}
    cand = [r for r, W in days.items() if len(W) >= pw + (8 if pw < 600 else 0)]
    pr = np.array([len(days[r]) for r in cand], float)
    pr /= pr.sum()
    items = []
    while len(items) < n:
        r = cand[rng.choice(len(cand), p=pr)]
        Wr = days[r]
        cs = [k for k in Wr.columns if k in AH and Wr[k].notna().sum() >= 60]
        c = cs[rng.integers(len(cs))]
        others = [k for k in cs if k != c]
        nd = int(rng.integers(0, 3))  # drop 0-2 more cameras, as in the real tasks (5-7 visible covariates)
        cams = sorted(rng.choice(others, size=max(3, len(others) - nd), replace=False).tolist()) if len(others) > 3 else others
        s = int(rng.integers(0, len(Wr) - pw + 1))
        if Wr[c].iloc[s:s + pw].notna().sum() < 20:
            continue
        Wm = Wr.copy()
        if r in dense:
            src = pats[int(rng.integers(len(pats)))]
            for k in cams:
                col = k if k in src.columns else src.columns[int(rng.integers(len(src.columns)))]
                keep = src[col].reindex(Wm.index).fillna(True).values.astype(bool)
                Wm.loc[~keep, k] = np.nan
        ctx = context(c, cams, {f, r}, days, info, FTV)
        fr = frame(Wm, r, info, cams, c, FTV)
        pre = fr.iloc[:s].copy()
        pre["y"] = np.nan
        order = slots(ctx, cams)
        full = fix_len(to_slots(pd.concat([ctx, pre, fr.iloc[s:s + pw]], ignore_index=True), order), CTX + pw)
        covs = [k for k in full.columns if k != "y"]
        items.append({"target": full.y.values, "past_covariates": {k: full[k].values for k in covs},
                      "future_covariates": {k: None for k in covs}})
    return items


def ft_tasks(f, dense, rel, rep, info, name="ft", pw=PW, starts=STARTS):
    """inference tasks for held-out day f (eval scenario and, for test days, the real test's hidden cameras)."""
    out = []
    for tag, d, targets in SCEN:
        if d != f:
            continue
        Wd = visible(tag, d, targets, rel, rep)
        for c in targets:
            cams = [k for k in Wd.columns if k in AH and Wd[k].notna().sum() >= 30]
            ctx = context(c, cams, {d}, {**dense, **rel}, info, FTV)
            order = slots(ctx, cams)
            fut = to_slots(frame(Wd, d, info, cams, None, FTV), order)
            ctx = to_slots(ctx, order)
            covs = [k for k in ctx.columns if k != "y"]
            for s in starts:
                pre = fut.iloc[:s].copy()
                pre["y"] = np.nan
                cx = fix_len(pd.concat([ctx, pre], ignore_index=True), CTX)
                out.append(dict(key=(name, tag, d, c, s), L=pw, target=cx["y"].values,
                                past_covariates={k: cx[k].values for k in covs},
                                future_covariates={k: fut[k].values[s:s + pw] for k in covs}))
    return out


def ft_payload(seed, full):
    return FT_PAY.with_name(f"{FT_PAY.stem}{'_full' if full else ''}{f'_s{seed}' if seed else ''}.pkl")


def ft_build(n=600, seed=0, full=0):
    """full=1: the whole 615-min day is predicted at once (no windows / prefix), training items likewise."""
    dense, rel, rep, info, _ = tables()
    pats = [W.notna() for W in list(rel.values()) + list(rep.values())]
    rng = np.random.default_rng(seed)
    pw, starts = (615, [0]) if full else (PW, STARTS)
    P = {}
    for f in DAYS:
        P[f] = {"train": ft_items(f, n, rng, dense, rel, info, pats, pw),
                "tasks": ft_tasks(f, dense, rel, rep, info, pw=pw, starts=starts)}
        print(f, "train items", len(P[f]["train"]), "tasks", len(P[f]["tasks"]), flush=True)
    pickle.dump(P, open(ft_payload(seed, full), "wb"))


def ft_run(run="hid_v1", steps=400, lr=1e-5, batch=32, out=FT_PRED, seed=0, zs=True, full=0):
    subprocess.run([sys.executable, "-m", "modal", "run", "modal_app/chronos_hidden.py::ft", "--payload",
                    str(ft_payload(seed, full)), "--out", str(out), "--run", run, "--steps", str(steps), "--lr", str(lr),
                    "--batch", str(batch), "--context", str(CTX), "--pred", str(615 if full else PW), "--min-past", str(CTX),
                    "--seed", str(seed)]
                   + ([] if zs else ["--no-zs"]), cwd=ROOT, check=True)


def score(g, p):
    r = {"pooled": np.abs(p - g.y.values).sum() / g.refabs.sum()}
    for d in DAYS:
        m = (g.day == d).values
        r[d[4:8]] = np.abs(p[m] - g.y.values[m]).sum() / g.refabs.values[m].sum()
    return r


def lodo_blend(g, cols):
    from expert import fit_weights
    P, y = g[cols].values, g.y.values
    pred, W = np.full(len(g), np.nan), {}
    for d in DAYS:
        te = (g.day == d).values
        w = fit_weights(P[~te], y[~te])
        W[d[4:8]] = dict(zip(cols, w))
        pred[te] = P[te] @ w
    return pred, W


def load_preds():
    pred = dict(pickle.load(open(PRED, "rb")))
    for f in sorted(CACHE.glob("chronos_hidden_ft_pred*.pkl")):  # fine-tuned runs: {fold: {key: r}}, key[0] = run name
        for fold, res in pickle.load(open(f, "rb")).items():
            pred.update(res)
    return pred


def evaluate(pick=None):
    pred = load_preds()
    dense, rel, rep, info, te = tables()
    S = series(pred, dense, rel, rep, info)
    for en, runs in FT_RUNS.items():
        ens = [r for r in runs if any(k[0] == r for k in S)]
        if len(ens) > 1:  # fine-tuning seed ensemble = mean of the seeds' medians
            for k in [k for k in S if k[0] == ens[0]]:
                S[(en,) + k[1:]] = pd.concat([S[(r,) + k[1:]] for r in ens], axis=1).mean(axis=1)
    b = pd.read_pickle(CACHE / "bank.pkl")
    g = b[(b.kind == "hidden") & b.cam.isin(["cam_B", "cam_G", "cam_D"])].copy().reset_index(drop=True)
    base_cols = ["gbm_mask", "tabpfn_v2", "tabpfn_latest"]
    g = g.dropna(subset=base_cols)
    g["v13"] = 0.8 * g.tabpfn_latest + 0.1 * g.tabpfn_v2 + 0.1 * g.gbm_mask
    order = list(VARIANTS)
    names = sorted({k[0] for k in S}, key=lambda n: (n not in order, order.index(n) if n in order else 0, n))
    keys = list(zip(g.day, g.cam, g.tod))
    vals = {name: [S[(name, "ev", d, c)].get(t, np.nan) for d, c, t in keys] for name in names}
    names = [f"chr_{n}" for n in names]
    for name in names:
        g[name] = vals[name[4:]]
    assert g[names].notna().all().all(), g[names].isna().sum()
    rows = {"v13 blend": score(g, g.v13.values)}
    for c in base_cols:
        rows[c] = score(g, g[c].values)
    lodo = {}
    for name in names:
        rows[name] = score(g, g[name].values)
        p, W = lodo_blend(g, base_cols + [name])
        lodo[name] = (score(g, p), W)
    p0, _ = lodo_blend(g, base_cols)
    print("\n=== standalone (sum|p-y| / sum refabs, cams B/G/D)")
    print(pd.DataFrame(rows).T.round(4).to_string())
    print("\n=== leave-one-day-out blends over [gbm_mask, tabpfn_v2, tabpfn_latest, chronos_<variant>]")
    lt = pd.DataFrame({"v13 fixed": score(g, g.v13.values), "LODO 3 base": score(g, p0),
                       **{f"LODO +{n}": lodo[n][0] for n in names}}).T.round(4)
    print(lt.to_string())
    pick = pick or min(names, key=lambda n: lodo[n][0]["pooled"])
    print(f"\npicked variant: {pick}; LODO weights per held-out day:")
    for d, w in lodo[pick][1].items():
        print(" ", d, {k: round(float(x), 1) for k, x in w.items()})
    sc, v13 = lodo[pick][0], score(g, g.v13.values)
    wins = sum(sc[d[4:8]] < v13[d[4:8]] for d in DAYS)
    ok = sc["pooled"] < v13["pooled"] and wins >= 3
    print(f"blend {sc['pooled']:.4f} vs v13 {v13['pooled']:.4f}; better on {wins}/4 days -> {'PASS' if ok else 'FAIL'}")
    s0 = score(g, p0)
    print(f"(like-for-like: vs LODO of the 3 base models {s0['pooled']:.4f}, better on "
          f"{sum(sc[d[4:8]] < s0[d[4:8]] for d in DAYS)}/4 days)")
    g[["day", "cam", "tod"]].assign(chronos_hidden=g[pick].values).to_pickle(CACHE / "chronos_hidden_rows.pkl")
    print("wrote", CACHE / "chronos_hidden_rows.pkl")
    if ok:
        h = te[te.kind == "hidden"]
        vals = [S[(pick[4:], "te", r, c)].get(m, np.nan) for r, c, m in zip(h.recording, h.unit, h.minute_of_day)]
        out = pd.DataFrame({"id": h.id.values, "chronos_hidden": vals})
        assert out.chronos_hidden.notna().all()
        out.to_csv(CACHE / "chronos_hidden_test.csv", index=False)
        print("wrote", CACHE / "chronos_hidden_test.csv", len(out))
    return g, lodo


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "run":
        run()
    elif cmd == "ftbuild":
        ft_build(*(int(a) for a in sys.argv[2:]))
    elif cmd == "ftrun":
        kw = dict(a.split("=") for a in sys.argv[2:])
        ft_run(run=kw.get("run", "hid_v1"), steps=int(kw.get("steps", 400)), lr=float(kw.get("lr", 1e-5)),
               batch=int(kw.get("batch", 32)), out=CACHE / f"chronos_hidden_ft_pred_{kw.get('run', 'hid_v1')}.pkl",
               seed=int(kw.get("seed", 0)), zs=kw.get("zs", "1") == "1", full=int(kw.get("full", 0)))
    elif cmd == "eval":
        evaluate(f"chr_{sys.argv[2]}" if len(sys.argv) > 2 else None)
