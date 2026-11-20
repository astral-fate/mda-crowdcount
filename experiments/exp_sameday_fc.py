"""Same-day context for the TabPFN forecaster: does adding the held-out day's own earlier released minutes to the
test-shaped 10k context (exp_masked_tab_fc) lower forecast error?

For each bank day d and each forecast `now` t of d:
  context = 10k rows sampled from the masked pool of the OTHER days (as exp_masked_tab_fc, bag b -> random_state 100+b)
          + same-day rows: forecast_rows on d's released table at pseudo-nows t' with every target t'+h <= t
            (identical to building on the table with all rows > t blanked: features only look back), up to N_SAME rows
            sampled with recency weight exp(-(t - t')/TAU), duplicated x1 or x3
  Xte     = the bank rows of (d, t), FC_FEATS rebuilt with forecast_rows on d's released table truncated at t
Arms: ctrl (pool only, same bags: isolates the same-day effect), x1, x3.  Replica days use the replica's released
table and a plaza profile without the held-out day (as the replica pipeline); test-day folds the train-day profile.

  python experiments/exp_sameday_fc.py build                       -> data/cache/sameday_fc_payload.pkl
  python -m modal run experiments/exp_sameday_fc.py --stage cv      -> data/cache/sameday_fc_pred.pkl
  python experiments/exp_sameday_fc.py eval                        -> data/cache/sameday_fc_rows.pkl + LODO tables
  (only if it wins)  python experiments/exp_sameday_fc.py build_test --arm x1
                     python -m modal run experiments/exp_sameday_fc.py --stage test
                     python experiments/exp_sameday_fc.py write_test  -> data/cache/sameday_fc_test.csv
"""
import pickle
import sys
from pathlib import Path

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
DAYS = ["20260911_1100", "20260912_1100", "20260918_1100", "20260919_1100"]
REPLICA = {"20260911_1100": "A", "20260912_1100": "B"}
ARMS = {"ctrl": 0, "x1": 1, "x3": 3}
BAGS = 3
N_SAME = 2000
TAU = 120.0
CHUNK = 20
P_FEATS = ["p_now", "p_tgt", "p_d", "p_d10", "p_d30"]

# ------------------------------------------------------------------ Modal (same image / weights cache as tabpfn_hidden)
image = modal.Image.debian_slim(python_version="3.11").pip_install("tabpfn", "pandas")
hf_cache = modal.Volume.from_name("mda-hf-cache", create_if_missing=True)
app = modal.App("mda-sameday-fc", image=image)
GPUS = ["L4", "A10G", "L40S", "A100", "T4"]


@app.function(gpu=GPUS, volumes={"/cache": hf_cache}, timeout=3600,
              env={"HF_HOME": "/cache/hf", "TABPFN_MODEL_CACHE_DIR": "/cache/tabpfn"})
def run_chunk(blob: bytes, tokens: dict) -> bytes:
    """blob: {"Xp","yp" (pool sample), "Xs","ys" (day's same-day rows), "arms", "cases": [(key, Xte, idx)]}.
    Context per case/arm = pool + k copies of Xs[idx]; returns {(key, arm): median log-change prediction}."""
    import os
    import time
    os.environ.update({k: v for k, v in tokens.items() if v})
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    P = pickle.loads(blob)
    out = {}
    for key, Xte, idx in P["cases"]:
        for arm, k in P["arms"].items():
            if k > 0 and len(idx) == 0:  # no same-day rows yet: identical to the pool-only context
                if (key, "ctrl") in out:
                    out[(key, arm)] = out[(key, "ctrl")]
                    continue
            t0 = time.time()
            Xtr = np.concatenate([P["Xp"]] + [P["Xs"][idx]] * k)
            ytr = np.concatenate([P["yp"]] + [P["ys"][idx]] * k)
            m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda",
                                                           ignore_pretraining_limits=True, random_state=0)
            m.fit(Xtr, ytr)
            out[(key, arm)] = np.asarray(m.predict(Xte, output_type="median"))
            print("done", key, arm, len(Xtr), f"{time.time() - t0:.1f}s", flush=True)
    hf_cache.commit()
    return pickle.dumps(out)


@app.local_entrypoint()
def main(stage: str = "cv"):
    env = ROOT / ".env"  # HF_TOKEN / TABPFN_TOKEN live in .env, never in code or logs
    tokens = {}
    for line in env.read_text().splitlines() if env.exists() else []:
        k, _, v = line.partition("=")
        if k.strip() in ("HF_TOKEN", "TABPFN_TOKEN"):
            tokens[k.strip()] = v.strip()
    blobs = pickle.load(open(CACHE / f"sameday_fc_{'test_payload' if stage == 'test' else 'payload'}.pkl", "rb"))
    if stage == "probe":  # timing check: the two latest nows of one chunk (most same-day rows)
        P = pickle.loads(blobs[-1])
        P["cases"] = P["cases"][-2:]
        blobs = [pickle.dumps(P)]
    print(len(blobs), "chunks", sum(len(b) for b in blobs) / 1e6, "MB")
    res = {}
    for r in run_chunk.starmap([(b, tokens) for b in blobs]):
        res.update(pickle.loads(r))
    out = CACHE / f"sameday_fc_{'pred' if stage == 'cv' else 'test_pred' if stage == 'test' else 'probe'}.pkl"
    pickle.dump(res, open(out, "wb"))
    print("wrote", out, len(res))


# ------------------------------------------------------------------ local: payloads
def _local():
    import warnings
    warnings.filterwarnings("ignore")
    for p in ("experiments", "src", "scripts"):
        if str(ROOT / p) not in sys.path:
            sys.path.insert(0, str(ROOT / p))
    import exp_tabpfn_fc_hidIM as FI
    return FI


def set_p(d, prof):
    """recompute the plaza-profile features for a given profile (they are functions of now, h only)."""
    g = lambda x: prof.reindex(np.asarray(x, int)).values
    t, h = d.now.values.astype(int), d.h.values.astype(int)
    d = d.copy()
    d["p_now"], d["p_tgt"] = g(t), g(t + h)
    d["p_d"], d["p_d10"], d["p_d30"] = g(t + h) - g(t), g(t + h) - g(t - 10), g(t + h + 15) - g(t)
    return d


def day_context(FI, hold, with_pool=True):
    """profile, released table, pool (other days + test-shaped masked rows) and same-day rows for one held-out day."""
    import pandas as pd
    import train as T
    from common import load, plaza_profile, wide
    from features import forecast_rows
    others = [r for r in FI.rows["recs"] if r != hold]
    wd = T.weekday_of(FI.rec, hold)
    if hold in REPLICA:  # replica: its released table; profile from its training days (all other recordings)
        prof = plaza_profile({r: FI.W[r] for r in others})
        te = pd.read_csv(ROOT / "data" / "replica" / REPLICA[hold] / "raw" / "test.csv")
        W = wide(te[te.id.isna()], FI.rec)[hold]
    else:
        prof, W = FI.prof, FI.W[hold]
    same = forecast_rows(W, W.index.values[15:], list(W.columns), prof, wd)
    if not with_pool:
        return prof, W, wd, None, same
    trn = pd.concat([set_p(FI.rows["fc"][r], prof).assign(rec=r) for r in others])
    msk = T.build_forecast_masked(FI.W, FI.rec, prof, others, 20)
    pool = pd.concat([trn, msk], ignore_index=True)
    print(hold, "pool", len(trn), "+ masked", len(msk), "| same-day rows", len(same), "| cams", list(W.columns), flush=True)
    return prof, W, wd, pool, same


def case_X(W, t, cams, prof, wd):
    """forecast features at `now` t on the released table with every row after t blanked."""
    from features import forecast_rows
    Wn = W.copy()
    Wn.loc[Wn.index > t, :] = np.nan
    return forecast_rows(Wn, [int(t)], cams, prof, wd, with_target=False)


def same_idx(same, t, seed):
    """indices of same-day rows usable at `now` t (target minute <= t), recency-weighted sample of <= N_SAME."""
    ok = np.where((same.now + same.h).values <= t)[0]
    if len(ok) <= N_SAME:
        return ok.astype(np.int32)
    w = np.exp(-(t - same.now.values[ok]) / TAU)
    return np.sort(np.random.default_rng(seed).choice(ok, N_SAME, replace=False, p=w / w.sum())).astype(np.int32)


def _blobs(pool, same, cases, tag):
    """one blob per (chunk of cases, bag); cases: [(key, Xte)]"""
    from features import FC_FEATS
    Xs = same[FC_FEATS].values.astype("float32")
    ys = (np.log1p(same.y) - same.lref).values.astype("float32")
    out = []
    for b in range(BAGS):
        smp = pool.sample(10000, random_state=100 + b)
        Xp, yp = smp[FC_FEATS].values.astype("float32"), (np.log1p(smp.y) - smp.lref).values.astype("float32")
        for i in range(0, len(cases), CHUNK):
            cs = [((tag, t, b), Xte, same_idx(same, t, 1000 * b + int(t))) for t, Xte in cases[i:i + CHUNK]]
            out.append(pickle.dumps(dict(Xp=Xp, yp=yp, Xs=Xs, ys=ys, arms=ARMS, cases=cs)))
    return out


def build():
    FI = _local()
    import pandas as pd
    from features import FC_FEATS
    bank = pd.read_pickle(CACHE / "bank.pkl")
    bank = bank[bank.kind == "forecast"]
    blobs, meta = [], []
    for hold in DAYS:
        prof, W, wd, pool, same = day_context(FI, hold)
        bd = bank[bank.day == hold]
        cases, full = [], []
        for t, g in bd.groupby("now"):
            d = case_X(W, t, sorted(g.cam.unique()), prof, wd)
            m = g[["cam", "h", "ref"]].merge(d, on=["cam", "h"], how="left", suffixes=("_bank", ""))
            assert m.lref.notna().all(), (hold, t)
            cases.append((int(t), m[FC_FEATS].values.astype("float32")))
            full.append(m.assign(now=int(t)))
            meta.append(pd.DataFrame(dict(day=hold, cam=m.cam.values, now=t, h=m.h.values, lref=m.lref.values,
                                          ref_bank=m.ref_bank.values, ref_built=m.ref.values)))
        if hold not in REPLICA:  # sanity: rebuilt Xte equals the cached cv2 rows the bank came from
            a = pd.concat(full)
            mm = a.merge(FI.rows["fc"][hold], on=["cam", "now", "h"], suffixes=("", "_c"))
            fs = [f for f in FC_FEATS if f != "h"]  # h is a merge key
            A_, C_ = mm[fs].values.astype(float), mm[[f + "_c" for f in fs]].values.astype(float)
            dif, nan = np.nanmax(np.abs(A_ - C_)), int((np.isnan(A_) != np.isnan(C_)).sum())
            print(f"  cached-row check: {len(mm)}/{len(a)} rows, max |feature diff| {dif:.2e}, NaN mismatches {nan}")
        n = [len(same_idx(same, t, 0)) for t, _ in cases]
        print(f"  {len(cases)} nows, same-day rows per now: min {min(n)} median {int(np.median(n))} max {max(n)}")
        blobs += _blobs(pool, same, cases, hold)
    meta = pd.concat(meta, ignore_index=True)
    print("ref built vs bank: max abs diff", float(np.abs(meta.ref_bank - meta.ref_built).max()))
    pickle.dump(blobs, open(CACHE / "sameday_fc_payload.pkl", "wb"))
    meta.to_pickle(CACHE / "sameday_fc_meta.pkl")
    print(len(blobs), "chunks,", sum(len(b) for b in blobs) / 1e6, "MB")


def check_truncation():
    """the same-day rows filtered by target <= t equal rows built on the table blanked after t."""
    FI = _local()
    from features import FC_FEATS, forecast_rows
    for hold in ("20260911_1100", "20260919_1100"):
        prof, W, wd, pool, same = day_context(FI, hold, with_pool=False)
        for t in (743, 955, 1166):
            Wn = W.copy()
            Wn.loc[Wn.index > t, :] = np.nan
            a = forecast_rows(Wn, W.index.values[15:][W.index.values[15:] < t], list(W.columns), prof, wd)
            b = same[(same.now + same.h) <= t]
            k = ["now", "cam", "h"]
            a, b = a.sort_values(k).reset_index(drop=True), b.sort_values(k).reset_index(drop=True)
            A_, B_ = a[FC_FEATS + ["y"]].values.astype(float), b[FC_FEATS + ["y"]].values.astype(float)
            print(hold, t, len(a), len(b), "max diff", float(np.nanmax(np.abs(A_ - B_))), "NaN mismatches",
                  int((np.isnan(A_) != np.isnan(B_)).sum()))


# ------------------------------------------------------------------ evaluation
def frame(pred, meta):
    import pandas as pd
    rows = []
    for (day, t), g in meta.groupby(["day", "now"]):
        r = g[["day", "cam", "now", "h"]].copy()
        for arm in ARMS:
            ps = [pred[((day, int(t), b), arm)] for b in range(BAGS) if ((day, int(t), b), arm) in pred]
            assert len(ps) == BAGS, (day, t, arm, len(ps))
            r[f"tabpfn_sd_{arm}"] = np.expm1(g.lref.values[:, None] + np.stack(ps, 1)).mean(1)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def evaluate():
    import pandas as pd
    _local()
    import expert as X
    pred = pickle.load(open(CACHE / "sameday_fc_pred.pkl", "rb"))
    meta = pd.read_pickle(CACHE / "sameday_fc_meta.pkl")
    f = frame(pred, meta)
    b = pd.read_pickle(CACHE / "bank.pkl")
    fc = b[b.kind == "forecast"].merge(f, on=["day", "cam", "now", "h"], how="left")
    assert fc[[f"tabpfn_sd_{a}" for a in ARMS]].notna().all().all()
    cols = ["tabpfn_v2_mask"] + [f"tabpfn_sd_{a}" for a in ARMS]
    R = lambda g, c: round(float(np.abs(g[c] - g.y).sum() / g.refabs.sum()), 4)
    print("\n=== 1. standalone TabPFN (ratio to reference MAE)")
    late = fc.now >= 960
    sl = [("pooled", fc)] + [(d[4:8], g) for d, g in fc.groupby("day")] + \
         [("A-H", fc[fc.cam_grp == "A-H"]), ("I-M", fc[fc.cam_grp == "I-M"]), ("now<16:00", fc[~late]), ("now>=16:00", fc[late])]
    print(pd.DataFrame({n: {c: R(g, c) for c in cols} for n, g in sl}).to_string())

    def bins(g, kind):  # forecast_gate_v2: camera group x level of the last released value
        lvl = pd.cut(g.ref, [-1, 40, 150, 1e9], labels=["lo", "mid", "hi"]).astype(str)
        return g.cam_grp + "|" + lvl
    X.bins = bins
    sets = {"gate v2 (bank)": ["gbm", "chronos", "tabpfn_v2_mask", "tabpfn_latest"]}
    for a in ARMS:
        sets[f"replace -> sd_{a}"] = ["gbm", "chronos", f"tabpfn_sd_{a}", "tabpfn_latest"]
    for a in ("x1", "x3"):
        sets[f"both + sd_{a}"] = ["gbm", "chronos", "tabpfn_v2_mask", f"tabpfn_sd_{a}", "tabpfn_latest"]
    print("\n=== 2. gated expert, leave-one-day-out (bins = camera group x ref level)")
    res = {}
    for name, c in sets.items():
        X.MODELS["forecast"] = c
        res[name] = X.lodo(fc.assign(kind="forecast"), "forecast", lams=(0.0,)).loc["gated l0.0"]
    res = pd.DataFrame(res).T
    print(res.to_string())
    base = res.loc["gate v2 (bank)"]
    days = [d[4:8] for d in DAYS]
    verdict = {}
    for name in res.index[1:]:
        r = res.loc[name]
        nd = int((r[days] < base[days]).sum())
        verdict[name] = (bool(r.pooled < base.pooled and nd >= 3), nd)
        print(f"{name:20s} pooled {r.pooled:.4f} vs {base.pooled:.4f}  better on {nd}/4 days  pass={verdict[name][0]}")
    best = min((n for n in res.index if n.startswith("replace -> sd_x") or n.startswith("both")), key=lambda n: res.loc[n].pooled)
    arm = best.split("sd_")[1]
    print("best same-day variant:", best, "-> tabpfn_sameday = arm", arm)
    out = fc[["day", "cam", "now", "h"]].copy()
    out["tabpfn_sameday"] = fc[f"tabpfn_sd_{arm}"].values
    for a in ARMS:
        out[f"tabpfn_sd_{a}"] = fc[f"tabpfn_sd_{a}"].values
    out.to_pickle(CACHE / "sameday_fc_rows.pkl")
    print("wrote", CACHE / "sameday_fc_rows.pkl", len(out))


# ------------------------------------------------------------------ real test (only if the CV check passes)
def build_test(arm):
    global ARMS
    FI = _local()
    import pandas as pd
    from common import load
    from features import FC_FEATS
    ARMS = {arm: ARMS[arm]}
    _, te, _ = load()
    H = te[te.id.notna() & (te.kind == "forecast")]
    blobs, meta = [], []
    for hold, Hr in H.groupby("recording"):
        prof, W, wd, pool, same = day_context(FI, hold)
        cases = []
        for t, gg in Hr.groupby("now_minute_of_day"):
            d = case_X(W, t, list(gg.unit.unique()), prof, wd)
            d = d.set_index([d.cam, (d.now + d.h).astype(int)]).reindex(
                pd.MultiIndex.from_arrays([gg.unit.values, gg.minute_of_day.values.astype(int)]))
            cases.append((int(t), d[FC_FEATS].values.astype("float32")))
            meta.append(pd.DataFrame(dict(id=gg.id.values, day=hold, now=int(t), lref=d.lref.values)))
        blobs += _blobs(pool, same, cases, hold)
    pickle.dump(blobs, open(CACHE / "sameday_fc_test_payload.pkl", "wb"))
    pd.concat(meta, ignore_index=True).assign(arm=arm).to_pickle(CACHE / "sameday_fc_test_meta.pkl")
    print(len(blobs), "chunks")


def write_test():
    import pandas as pd
    meta = pd.read_pickle(CACHE / "sameday_fc_test_meta.pkl")
    pred = pickle.load(open(CACHE / "sameday_fc_test_pred.pkl", "rb"))
    arm = meta.arm.iloc[0]
    parts = []
    for (day, t), g in meta.groupby(["day", "now"], sort=False):
        ps = np.stack([pred[((day, int(t), b), arm)] for b in range(BAGS)], 1)
        parts.append(pd.DataFrame(dict(id=g.id.values, tabpfn_sameday=np.clip(np.expm1(g.lref.values[:, None] + ps).mean(1), 0, None))))
    out = pd.concat(parts, ignore_index=True)
    print(out.describe(), out.tabpfn_sameday.isna().sum(), "NaN")
    out.to_csv(CACHE / "sameday_fc_test.csv", index=False)
    print("wrote", CACHE / "sameday_fc_test.csv", len(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_test":
        build_test(sys.argv[sys.argv.index("--arm") + 1])
    else:
        {"build": build, "eval": evaluate, "check": check_truncation, "write_test": write_test}[cmd]()
