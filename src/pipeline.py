"""Config-driven pipeline stages. Each stage writes its own artefact so later stages never retrain:

  gbm      -> data/preds/<name>/gbm.csv        (every hole, GBM ensembles; models in models/<name>/)
  chronos  -> data/preds/<name>/chronos.csv    (forecast holes, fine-tuned Chronos-2 run on Modal)
  blend    -> submissions/<name>.csv           (+ copy in models/<name>/submission.csv)
  check    -> validates the submission file against sample_submission.csv

Rules respected: a test recording's models never train on that recording, except missing-gap models,
which may use the whole released table (same-day simulated gaps on released rows only); forecast and
hidden-future features only use rows at or before each hole's `now`.
"""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F  # noqa: E402
import lowrank  # noqa: E402
import train as T  # noqa: E402
from common import RAW, ROOT, SUB, TRAIN_CAMS, load, plaza_profile, wide  # noqa: E402
from common import ALL_CAMS, GPU, gpu_cmd  # noqa: E402
from features import (FC_FEATS, MS_FEATS, MS_FEATS_V2, MS_FEATS_V3, PR_COLS, forecast_rows, hidden_feats,  # noqa: E402
                      hidden_future_feats, hidden_future_rows, hidden_rows, missing_rows)

SIZES = {"BIG": T.BIG, "SMALL": T.SMALL}


def weight_fn(kind):
    return {"none": lambda lvl: None, "sqrt": lambda lvl: np.sqrt(np.asarray(lvl, float) + 1),
            "level": lambda lvl: np.asarray(lvl, float) + 1}[kind]


def preds_dir(cfg):
    d = ROOT / "data" / "preds" / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def smooth_labels(d, W_by, k, cams, times, recs):
    """replace labels by a centred k-minute rolling median of the true counts (training only; scoring stays raw)."""
    S = {r: W_by[r].rolling(k, center=True, min_periods=1).median() for r in set(recs)}
    out = np.array([S[r][c].get(t, np.nan) if c in S[r].columns else np.nan for r, c, t in zip(recs, cams, times)], float)
    return np.where(np.isnan(out), d.y.values, out)


def _masked(cfg, kind, base, build, W_all, recs):
    """optionally add test-shaped rows (dense days re-masked with random 30-min blank schedules)."""
    ma = cfg["gbm"][kind].get("mask_aug")
    if not ma:
        return base
    return T.with_masked(base, build(ma["K"]), ma.get("mode", "add"), W_all, recs)


def fc_train_rows(cfg, W_all, rec, prof, recs):
    return _masked(cfg, "forecast", T.build_forecast(W_all, rec, prof, recs),
                   lambda K: T.build_forecast_masked(W_all, rec, prof, recs, K), W_all, recs)


def hidden_train_rows(cfg, W_all, rec, prof, recs, tgt, vis):
    return _masked(cfg, "hidden", T.build_hidden(W_all, rec, prof, recs, tgt, vis),
                   lambda K: T.build_hidden_masked(W_all, rec, prof, recs, tgt, vis, K), W_all, recs)


def hf_train_rows(cfg, W_all, rec, prof, recs, tgt, vis):
    return _masked(cfg, "hidden_future", T.build_hf(W_all, rec, prof, recs, tgt, vis),
                   lambda K: T.build_hf_masked(W_all, rec, prof, recs, tgt, vis, K), W_all, recs)


def set_gap_lengths(cfg, te):
    """gap_lengths: test -> simulated training gaps follow the lengths of the test's own missing holes."""
    if cfg["gbm"]["missing"].get("gap_lengths") != "test":
        T.GAP_LENGTHS = None
        return
    lens = []
    for r, g in te[te.kind == "missing"].groupby("recording"):
        for c, gc in g.sort_values("minute_of_day").groupby("unit"):
            m = gc.minute_of_day.values.astype(int)
            cut = np.r_[0, np.where(np.diff(m) > 3)[0] + 1, len(m)]
            lens += [int(m[b - 1] - m[a] + 1) for a, b in zip(cut[:-1], cut[1:])]
    T.GAP_LENGTHS = [L for L in lens if L >= 3]
    print(f"simulated gap lengths drawn from {len(T.GAP_LENGTHS)} test gaps (median {np.median(T.GAP_LENGTHS):.0f})")


def hole_gaps(M):
    gaps = []
    for c, g in M.groupby("unit"):
        m = g.minute_of_day.values
        starts = np.r_[0, np.where(np.diff(m) > 1)[0] + 1]
        ends = np.r_[starts[1:] - 1, len(m) - 1]
        gaps += [(c, int(m[s]), int(m[e])) for s, e in zip(starts, ends)]
    return gaps


def same_day_missing_rows(W, rec, prof, r, sd):
    """simulated gaps on the test recording's own released rows (real holes are already NaN)."""
    out = []
    for j in range(sd["rounds"]):
        T.RNG = np.random.default_rng(5000 + j)
        gaps = T.simulate_gaps(W, sd["gaps"])
        Wb = W.copy()
        for c, s, e in gaps:
            Wb.loc[s:e, c] = np.nan
        d = missing_rows(Wb, gaps, prof, T.weekday_of(rec, r), truth=W, LR=lowrank.complete(Wb))
        out.append(d[d.y.notna() & d.ref.notna()])
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ stage: gbm
def stage_gbm(cfg, retrain=False, infer=False):
    g = cfg["gbm"]
    st = T.Store(cfg["name"], retrain=retrain, infer_only=infer)
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    W_all = {**W_tr, **W_te}
    set_gap_lengths(cfg, te)
    pf = st.dir / "profile.csv"
    if pf.exists() and not retrain:
        prof = pd.read_csv(pf, index_col=0).iloc[:, 0]
    else:
        prof = plaza_profile(W_tr)
        prof.rename("profile").to_csv(pf)
    holes = te[te.id.notna()].copy()
    preds = {}
    for r, W in W_te.items():
        wd = T.weekday_of(rec, r)
        H = holes[holes.recording == r]
        recs = list(W_tr) + [o for o in W_te if o != r]

        # forecast
        cf = g["forecast"]

        def xy_fc():
            d = fc_train_rows(cfg, W_all, rec, prof, recs)
            y = d.y.values
            if cf.get("target_smooth"):
                y = smooth_labels(d, W_all, cf["target_smooth"], d.cam.values, (d.now + d.h).values, d.rec.values)
            return d, np.log1p(y) - d.lref, weight_fn(cf["weight"])(d.ref)
        mf = st.ens(f"forecast_{r}", xy_fc, FC_FEATS, SIZES[cf["size"]])
        for now, gg in H[H.kind == "forecast"].groupby("now_minute_of_day"):
            Wn = W.copy()
            Wn.loc[Wn.index > now, :] = np.nan
            d = forecast_rows(Wn, [int(now)], list(gg.unit.unique()), prof, wd, with_target=False)
            d["pred"] = np.expm1(d.lref + mf.predict(d[FC_FEATS]))
            look = {(x.cam, int(x.now + x.h)): x.pred for x in d.itertuples()}
            for x in gg.itertuples():
                preds[x.id] = look.get((x.unit, int(x.minute_of_day)), np.nan)

        # hidden + hidden-future
        vis_all = [c for c in TRAIN_CAMS if c not in T.HIDDEN[r]]
        ch, chf = g["hidden"], g["hidden_future"]
        for tgt in T.HIDDEN[r]:
            mh = st.ens(f"hidden_{tgt}_{r}", lambda: (lambda d: (d, np.log1p(d.y), weight_fn(ch["weight"])(d.y)))(
                hidden_train_rows(cfg, W_all, rec, prof, recs, tgt, vis_all)), hidden_feats(vis_all), SIZES[ch["size"]])
            hte = hidden_rows(W, tgt, vis_all, prof, wd, with_target=False)
            ph = pd.Series(np.expm1(mh.predict(hte[hidden_feats(vis_all)])), index=hte.index)
            for x in H[(H.kind == "hidden") & (H.unit == tgt)].itertuples():
                preds[x.id] = ph.get(x.minute_of_day, np.nan)
            mhf = st.ens(f"hidden_future_{tgt}_{r}", lambda: (lambda d: (d, np.log1p(d.y), weight_fn(chf["weight"])(d.y)))(
                hf_train_rows(cfg, W_all, rec, prof, recs, tgt, vis_all)), hidden_future_feats(vis_all), SIZES[chf["size"]])
            wv = chf.get("via_forecast", 0.0)
            if wv:  # hidden mapping on point values, applied to the forecast ensemble's visible-camera forecasts
                hs_f = [f"{v}_x" for v in vis_all] + ["tod", "sat"] + PR_COLS
                mhs = st.ens(f"hidden_simple_{tgt}_{r}", lambda: (lambda d: (d, np.log1p(d.y)))(
                    hidden_train_rows(cfg, W_all, rec, prof, recs, tgt, vis_all)), hs_f, SIZES[ch["size"]])
            for now, gg in H[(H.kind == "hidden-future") & (H.unit == tgt)].groupby("now_minute_of_day"):
                Wn = W.copy()
                Wn.loc[Wn.index > now, :] = np.nan
                d = hidden_future_rows(Wn, tgt, vis_all, [int(now)], prof, wd, with_target=False)
                d["pred"] = np.expm1(mhf.predict(d[hidden_future_feats(vis_all)]))
                if wv:
                    fc = forecast_rows(Wn, [int(now)], [v for v in vis_all if v in Wn.columns], prof, wd,
                                       with_target=False)
                    fc["lp"] = fc.lref + mf.predict(fc[FC_FEATS])
                    FP = fc.pivot_table(index="h", columns="cam", values="lp")
                    X = pd.DataFrame({f"{v}_x": FP[v].reindex(d.h).values if v in FP.columns else np.nan
                                      for v in vis_all})
                    X["tod"] = (d.now + d.h).values
                    X["sat"] = int(F._wd(wd) == "Sat")
                    X = F.add_prayer(X, wd, "tod")
                    d["pred"] = (1 - wv) * d["pred"].values + wv * np.expm1(mhs.predict(X[hs_f]))
                look = dict(zip((d.now + d.h).astype(int), d.pred))
                for x in gg.itertuples():
                    preds[x.id] = look.get(int(x.minute_of_day), np.nan)

        # missing (others' simulated gaps + same-day simulated gaps on this recording's released rows)
        cm = g["missing"]

        def xy_ms():
            parts = []
            for k in range(cm["rounds"]):
                T.RNG = np.random.default_rng(100 + k)
                parts.append(T.build_missing(W_all, rec, prof, recs))
            d = pd.concat(parts, ignore_index=True)
            w = weight_fn(cm["weight"])(d.ref)
            w = np.ones(len(d)) if w is None else w
            if cm["same_day"]["enabled"]:
                sd = same_day_missing_rows(W, rec, prof, r, cm["same_day"])
                ws = weight_fn(cm["weight"])(sd.ref)
                ws = (np.ones(len(sd)) if ws is None else ws) * cm["same_day"]["multiplier"]
                d, w = pd.concat([d, sd], ignore_index=True), np.r_[w, ws]
            return d, np.log1p(d.y) - d.lref, w
        ms_feats = {"v2": MS_FEATS_V2, "v3": MS_FEATS_V3}.get(cm.get("features"), MS_FEATS)  # v3 = + partner p_loo
        mm = st.ens(f"missing_{r}", xy_ms, ms_feats, SIZES[cm["size"]])
        M = H[H.kind == "missing"].sort_values(["unit", "minute_of_day"])
        d = missing_rows(W, hole_gaps(M), prof, wd, LR=lowrank.complete(W))
        d["pred"] = np.expm1(d.lref + cm["shrink"] * mm.predict(d[ms_feats]))
        look = {(x.cam, int(x.minute_of_day)): x.pred for x in d.itertuples()}
        for x in M.itertuples():
            preds[x.id] = look.get((x.unit, int(x.minute_of_day)), np.nan)
        print(f"  gbm done for {r}", flush=True)

    out = holes[["id", "recording", "unit", "kind", "minute_of_day", "now_minute_of_day"]].copy()
    out["gbm"] = out.id.map(preds)
    st.save_meta(config=cfg)
    path = preds_dir(cfg) / "gbm.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({out.gbm.notna().sum()}/{len(out)} holes predicted)")


# ------------------------------------------------------------------ stage: tabpfn
def stage_tabpfn(cfg):
    """TabPFN (pretrained in-context regressor, Modal GPU) for hidden and hidden-future holes.
    Same training data as the GBMs (train days + other test day); hidden-future rows only use data <= now."""
    c = cfg.get("tabpfn", {})
    if not c.get("enabled"):
        print("tabpfn disabled in config")
        return
    if "mask_aug" in c or "mask_kinds" in c:  # TabPFN's own test-shaped-row settings, independent of the GBMs'
        import copy
        cfg = copy.deepcopy(cfg)
        for k in ("forecast", "hidden", "hidden_future"):
            if "mask_aug" in c:  # explicit per-kind setting, e.g. {forecast: {K: 20}}
                if c["mask_aug"].get(k):
                    cfg["gbm"][k]["mask_aug"] = c["mask_aug"][k]
                else:
                    cfg["gbm"][k].pop("mask_aug", None)
            elif k not in c["mask_kinds"]:  # older configs: keep the GBM setting only for the listed kinds
                cfg["gbm"][k].pop("mask_aug", None)
    tr, te, rec = load()
    W_tr, W_te = wide(tr, rec), wide(te[te.id.isna()], rec)
    W_all = {**W_tr, **W_te}
    prof = pd.read_csv(ROOT / "models" / cfg["name"] / "profile.csv", index_col=0).iloc[:, 0]
    set_gap_lengths(cfg, te)
    holes = te[te.id.notna()]
    ts = c.get("target_smooth", {})  # per kind: rolling-median window for training labels (0/absent = raw)
    payload, index = {}, {}
    for r, W in W_te.items():
        wd = T.weekday_of(rec, r)
        recs = list(W_tr) + [o for o in W_te if o != r]
        vis = [v for v in TRAIN_CAMS if v not in T.HIDDEN[r]]
        vis_h = [v for v in ALL_CAMS if v not in T.HIDDEN[r]] if c.get("hidden_use_IM") else vis
        H = holes[holes.recording == r]
        if c.get("forecast"):  # context: 10k rows sampled from the GBM's training rows; bagged over samples
            trn_all = fc_train_rows(cfg, W_all, rec, prof, recs)
            if c.get("forecast_context_from") == "masked" and "sched" in trn_all:  # only test-shaped rows
                trn_all = trn_all[trn_all.sched.notna()]
            parts, ids = [], []
            for now, gg in H[H.kind == "forecast"].groupby("now_minute_of_day"):
                Wn = W.copy()
                Wn.loc[Wn.index > now, :] = np.nan
                d = forecast_rows(Wn, [int(now)], list(gg.unit.unique()), prof, wd, with_target=False)
                d = d.set_index([d.cam, (d.now + d.h).astype(int)]).reindex(
                    pd.MultiIndex.from_arrays([gg.unit.values, gg.minute_of_day.values.astype(int)]))
                parts.append(d)
                ids.append(gg.id.values)
            te_fc = pd.concat(parts)
            for b in range(c.get("forecast_bags", 1)):
                trn = trn_all.sample(c.get("forecast_context", 10000), random_state=100 + b)
                yv = trn.y.values
                if ts.get("forecast"):
                    yv = smooth_labels(trn, W_all, ts["forecast"], trn.cam.values, (trn.now + trn.h).values, trn.rec.values)
                payload[f"fc|{r}|{b}"] = dict(Xtr=trn[FC_FEATS].values.astype("float32"),
                                              ytr=(np.log1p(yv) - trn.lref.values).astype("float32"),
                                              Xte=te_fc[FC_FEATS].values.astype("float32"))
                index[f"fc|{r}|{b}"] = (np.concatenate(ids), te_fc.lref.values)  # log change from the last value
        if c.get("missing"):  # context: the test day's own simulated gaps (8k) + other days (2k), as validated
            cm = cfg["gbm"]["missing"]
            sd = same_day_missing_rows(W, rec, prof, r, cm["same_day"])
            T.RNG = np.random.default_rng(100)
            oth = T.build_missing(W_all, rec, prof, recs)
            ctx = pd.concat([sd.assign(rec=r).sample(min(8000, len(sd)), random_state=0),
                             oth.sample(min(2000, len(oth)), random_state=0)])
            if ts.get("missing"):
                ctx = ctx.assign(y=smooth_labels(ctx, W_all, ts["missing"], ctx.cam.values, ctx.minute_of_day.values, ctx.rec.values))
            M = H[H.kind == "missing"]
            d = missing_rows(W, hole_gaps(M.sort_values(["unit", "minute_of_day"])), prof, wd, LR=lowrank.complete(W))
            d = d.merge(M[["id", "unit", "minute_of_day"]].rename(columns={"unit": "cam"}), on=["cam", "minute_of_day"])
            payload[f"ms|{r}"] = dict(Xtr=ctx[MS_FEATS_V2].values.astype("float32"),
                                      ytr=(np.log1p(ctx.y) - ctx.lref).values.astype("float32"),
                                      Xte=d[MS_FEATS_V2].values.astype("float32"))
            index[f"ms|{r}"] = (d.id.values, d.lref.values)  # predicts log correction of the interpolation
        for tgt in T.HIDDEN[r]:
            f = hidden_feats(vis_h)
            trn = hidden_train_rows(cfg, W_all, rec, prof, recs, tgt, vis_h)
            if ts.get("hidden"):
                trn = trn.assign(y=smooth_labels(trn, W_all, ts["hidden"], [tgt] * len(trn), trn.tod.values, trn.rec.values))
            hte = hidden_rows(W, tgt, vis_h, prof, wd, with_target=False)
            hh = H[(H.kind == "hidden") & (H.unit == tgt)]
            xt = hte.reindex(hh.minute_of_day.values)
            payload[f"hidden|{r}|{tgt}"] = dict(Xtr=trn[f].values.astype("float32"),
                                                ytr=np.log1p(trn.y.values).astype("float32"),
                                                Xte=xt[f].values.astype("float32"))
            index[f"hidden|{r}|{tgt}"] = (hh.id.values, None)
            for sd in c.get("hidden_seeds", [])[1:]:  # TabPFN seed ensemble (averaged per hole by the pivot below)
                payload[f"hidden|{r}|{tgt}|rs{sd}"] = dict(payload[f"hidden|{r}|{tgt}"], rs=sd)
                index[f"hidden|{r}|{tgt}|rs{sd}"] = index[f"hidden|{r}|{tgt}"]
            f = hidden_future_feats(vis)
            trn = hf_train_rows(cfg, W_all, rec, prof, recs, tgt, vis)
            if ts.get("hidden_future"):
                trn = trn.assign(y=smooth_labels(trn, W_all, ts["hidden_future"], [tgt] * len(trn), trn.tod.values, trn.rec.values))
            parts, ids = [], []
            for now, gg in H[(H.kind == "hidden-future") & (H.unit == tgt)].groupby("now_minute_of_day"):
                Wn = W.copy()
                Wn.loc[Wn.index > now, :] = np.nan
                d = hidden_future_rows(Wn, tgt, vis, [int(now)], prof, wd, with_target=False)
                d = d.set_index((d.now + d.h).astype(int)).reindex(gg.minute_of_day.values)
                parts.append(d[f])
                ids.append(gg.id.values)
            payload[f"hf|{r}|{tgt}"] = dict(Xtr=trn[f].values.astype("float32"),
                                            ytr=np.log1p(trn.y.values).astype("float32"),
                                            Xte=pd.concat(parts).values.astype("float32"))
            index[f"hf|{r}|{tgt}"] = (np.concatenate(ids), None)
    pdir = preds_dir(cfg)
    pay = pdir / "tabpfn_payload.pkl"
    pickle.dump(payload, open(pay, "wb"))
    pickle.dump(index, open(pdir / "tabpfn_index.pkl", "wb"))  # hole ids per payload key (lets a run resume)
    del payload
    procs = {}
    for v in c["versions"]:  # Modal: both versions in parallel; local GPU (6 GB): one after the other
        out = pdir / f"tabpfn_{v}.pkl"
        cmd = gpu_cmd("tabpfn", pay, out, version=v)
        print("$", " ".join(cmd), flush=True)
        procs[v] = (subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), out)
        if GPU != "modal":
            procs[v][0].wait()
    rows = []
    for v, (p, out) in procs.items():
        _, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"tabpfn {v} failed:\n{err.decode(errors='ignore')[-2000:]}")
        pred = pickle.load(open(out, "rb"))
        for k, (ids, offset) in index.items():
            lp = pred[k] if offset is None else offset + pred[k]
            rows.append(pd.DataFrame({"id": ids, "version": v, "tabpfn": np.clip(np.expm1(lp), 0, None)}))
    d = pd.concat(rows).pivot_table(index="id", columns="version", values="tabpfn").add_prefix("tabpfn_")
    d.reset_index().to_csv(pdir / "tabpfn.csv", index=False)
    print(f"wrote {pdir / 'tabpfn.csv'} ({len(d)} holes, versions {list(procs)})")


# ------------------------------------------------------------------ stage: chronos
def chronos_paths(c):
    """config chronos.pred / extra_preds as paths; "{rep}" becomes the replica copy tag (MDA_REP, bank v2)."""
    rep = os.environ.get("MDA_REP", "")
    return ROOT / c["pred"].format(rep=rep), [ROOT / x.format(rep=rep) for x in c.get("extra_preds", [])]


def stage_chronos(cfg):
    c = cfg["chronos"]
    if not c["enabled"]:
        print("chronos disabled in config")
        return
    pred_path, extra_paths = chronos_paths(c)
    if not pred_path.exists():  # rebuild from scratch on Modal (TSMixup fine-tune, one model per test day)
        py = sys.executable
        for cmd in ([py, "src/chronos_tasks.py", "build"], [py, "src/chronos_ft_tasks.py", "build"],
                    [py, "src/chronos_mixup.py"],
                    gpu_cmd("chronos_ft", "data/cache/chronos_ft_payload_mixup.pkl", pred_path, run="ft_mixup",
                            steps=2000)):
            print("$", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
    look = {}  # mean over every listed fine-tune (seed ensemble)
    paths = extra_paths + [pred_path]
    for pp in paths:
        pred = pickle.load(open(pp, "rb"))
        for res in pred.values():
            for key, m in res[c.get("use", "ft")].items():  # "ft" = fine-tuned, "zero" = pretrained as is
                if key[0] == "test":
                    _, r, now, cam = key
                    for h in range(15):
                        look.setdefault((r, int(now), cam, int(now) + h + 1), []).append(max(float(m[h]), 0.0))
    look = {k: float(np.mean(v)) for k, v in look.items()}
    print(f"chronos: averaged {len(paths)} runs ({c.get('use', 'ft')})")
    _, te, _ = load()
    H = te[te.id.notna() & (te.kind == "forecast")]
    out = pd.DataFrame({"id": H.id, "chronos": [look.get((x.recording, int(x.now_minute_of_day), x.unit,
                                                          int(x.minute_of_day)), np.nan) for x in H.itertuples()]})
    path = preds_dir(cfg) / "chronos.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({out.chronos.notna().sum()}/{len(out)} forecast holes)")


# ------------------------------------------------------------------ stage: imputer
def stage_imputer(cfg):
    """fine-tuned two-way Chronos-2 gap filler (scripts/chronos_imputer.py: one Modal fine-tune per test day,
    never trained on that day) -> data/preds/<name>/chronos_ms_ft.csv"""
    c = cfg.get("imputer", {})
    if not c.get("enabled"):
        print("imputer disabled in config")
        return
    src = ROOT / c["pred"]
    if not src.exists():
        for step in ("build", "run", "collect"):
            subprocess.run([sys.executable, "scripts/chronos_imputer.py", step], cwd=ROOT, check=True)
    d = pd.read_csv(src)
    d.to_csv(preds_dir(cfg) / "chronos_ms_ft.csv", index=False)
    print(f"imputer: {d.chronos_ms_ft.notna().sum()}/{len(d)} missing holes from {src.name}")


# ------------------------------------------------------------------ stage: gapfill
def stage_gapfill(cfg):
    """Chronos-2 two-directional gap filling for missing holes (src/gapfill.py, zero-shot on Modal)."""
    if not cfg.get("gapfill", {}).get("enabled"):
        print("gapfill disabled in config")
        return
    import gapfill
    gapfill.run(preds_dir(cfg) / "chronos_ms.csv")


# ------------------------------------------------------------------ stage: blend + check
def strict_mode(cfg):
    """strict = refuse partial model coverage and reference fallbacks (cfg blend.strict or env MDA_STRICT=1)."""
    import os
    return bool(cfg.get("blend", {}).get("strict")) or os.environ.get("MDA_STRICT") == "1"


def blend_rows(d, m, wts, strict=False):
    """weighted mean over model columns for rows m. Lenient: renormalise over the models present per row and fall
    back to gbm where none is. Strict: raise naming every model with missing output (audit 2026-11-07)."""
    n = int(m.sum())
    num = np.zeros(n); den = np.zeros(n)
    gaps = {}
    for col, w in wts.items():
        x = d.loc[m, col].values.astype(float) if col in d.columns else np.full(n, np.nan)
        ok = ~np.isnan(x)
        if not ok.all():
            gaps[col] = int((~ok).sum())
        num[ok] += w * x[ok]; den[ok] += w
    if gaps and strict:
        raise ValueError(f"blend: missing model output {gaps} of {n} rows (strict mode)")
    kind = d.loc[m, "kind"].iloc[0] if n and "kind" in d.columns else "?"
    print(f"blend {kind:13s} {wts}  (rows with all models: {n - max(gaps.values(), default=0)}/{n}; gaps {gaps or 'none'})")
    return np.where(den > 0, num / np.maximum(den, 1e-12), d.loc[m, "gbm"].values)


def stage_blend(cfg):
    pdir = preds_dir(cfg)
    src = cfg.get("gbm_from", cfg["name"])  # a config may reuse another run's GBM predictions
    d = pd.read_csv(ROOT / "data" / "preds" / src / "gbm.csv")
    (ROOT / "models" / cfg["name"]).mkdir(parents=True, exist_ok=True)
    d["people"] = d.gbm
    c = cfg["chronos"]
    if "blend" not in cfg and c["enabled"] and (pdir / "chronos.csv").exists():
        ch = pd.read_csv(pdir / "chronos.csv")
        d = d.merge(ch, on="id", how="left")
        m = (d.kind == "forecast") & d.chronos.notna()
        d.loc[m, "people"] = (1 - c["weight"]) * d.loc[m, "gbm"] + c["weight"] * d.loc[m, "chronos"]
        print(f"blended chronos into {int(m.sum())} forecast holes (w={c['weight']})")
    t = cfg.get("tabpfn", {})
    if "blend" not in cfg and t.get("enabled") and (pdir / "tabpfn.csv").exists():
        tp = pd.read_csv(pdir / "tabpfn.csv")
        cols = [f"tabpfn_{v}" for v in t["versions"] if f"tabpfn_{v}" in tp.columns]
        tp["tabpfn"] = tp[cols].mean(axis=1)
        d = d.merge(tp[["id", "tabpfn"]], on="id", how="left")
        for kind, key in (("hidden", "hidden"), ("hidden-future", "hidden_future")):
            w = t[key]["weight"]
            m = (d.kind == kind) & d.tabpfn.notna()
            d.loc[m, "people"] = (1 - w) * d.loc[m, "people"] + w * d.loc[m, "tabpfn"]
            print(f"blended tabpfn ({'+'.join(cols)}) into {int(m.sum())} {kind} holes (w={w:.3f})")
    if "blend" in cfg:  # generic: per hole kind, weights over model columns, renormalised over available ones
        for name in ("chronos", "tabpfn", "chronos_ms", "chronos_ms_ft", "chronos_hidden", "fm_hf", "change_hf"):
            f = pdir / f"{name}.csv"
            if f.exists() and name not in d.columns and not any(col.startswith(name + "_") for col in d.columns):
                x = pd.read_csv(f)
                d = d.merge(x[["id"] + [c for c in x.columns if c == name or c.startswith(name + "_")]], on="id", how="left")
        kind_key = {"forecast": "forecast", "hidden": "hidden", "hidden-future": "hidden_future", "missing": "missing"}
        for kind, key in kind_key.items():
            wts = cfg["blend"].get(key, {"gbm": 1.0})
            m = d.kind == kind
            d.loc[m, "people"] = blend_rows(d, m, wts, strict=strict_mode(cfg))
    if cfg.get("gate", {}).get("forecast"):
        d = apply_forecast_gate(d, ROOT / cfg["gate"]["forecast"])
    if cfg.get("gate", {}).get("missing"):
        d = apply_group_gate(d, ROOT / cfg["gate"]["missing"], "missing")
    ss = pd.read_csv(RAW / "sample_submission.csv")
    sub = ss[["id"]].merge(d[["id", "people"]], on="id", how="left")
    n_fill = int(sub.people.isna().sum())
    if n_fill and strict_mode(cfg):
        raise ValueError(f"{n_fill} holes have no prediction and would fall back to the reference (strict mode)")
    fallback = pd.Series(ss.set_index("id").people.reindex(sub.id).values, index=sub.index)
    sub["people"] = sub.people.fillna(fallback).clip(lower=0).round(3)
    SUB.mkdir(exist_ok=True)
    path = SUB / f"{cfg['name']}.csv"
    sub.to_csv(path, index=False)
    sub.to_csv(ROOT / "models" / cfg["name"] / "submission.csv", index=False)
    print(f"wrote {path}; {n_fill} holes fell back to the reference baseline")
    stage_check(cfg)


def released_noise(rel):
    """relative minute noise per (recording, camera) from released rows: median |x - centred 9-min median| / level
    (busy cameras ~3%, quiet ones up to ~16%; docs/data_explained.md)."""
    out = {}
    for (r, c), g in rel.groupby(["recording", "unit"]):
        s = g.set_index("minute_of_day").people.sort_index()
        s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
        med = s.rolling(9, center=True, min_periods=5).median()
        out[(r, c)] = float(((s - med).abs() / med).median())
    return out


def interp_ref(te, holes):
    """host reference for missing holes: linear interpolation between the nearest released minutes of the camera."""
    rel = te[te.id.isna()]
    W = {r: g.pivot_table(index="minute_of_day", columns="unit", values="people") for r, g in rel.groupby("recording")}
    out = {}
    for x in holes.itertuples():
        a = W[x.recording][x.unit].dropna()
        lo, hi = a.loc[:x.minute_of_day - 1], a.loc[x.minute_of_day + 1:]
        if len(lo) and len(hi):
            t0, t1 = lo.index[-1], hi.index[0]
            out[x.id] = lo.iloc[-1] + (x.minute_of_day - t0) / (t1 - t0) * (hi.iloc[0] - lo.iloc[-1])
        else:
            out[x.id] = lo.iloc[-1] if len(lo) else hi.iloc[0]
    return out


def apply_group_gate(d, gate_path, kind):
    """blend weights per camera group (A-H / I-M) for one hole kind, renormalised over available models.
    With "noise_edges" in the gate file the bins are group x the camera's released minute noise that day
    (calm / mid / jumpy), and "ref" (linear interpolation) can be one of the experts."""
    gate = json.loads(Path(gate_path).read_text())
    im = {f"cam_{c}" for c in "IJKLM"}
    m = (d.kind == kind).values
    grp = np.where(d.unit.isin(im), "I-M", "A-H")
    if "noise_edges" in gate:
        _, te, _ = load()
        nz = released_noise(te[te.id.isna()])
        lo, hi = gate["noise_edges"]
        lvl = np.array([nz.get((r, c), np.nan) for r, c in zip(d.recording, d.unit)])
        grp = np.char.add(grp.astype(str), np.where(lvl < lo, "|calm", np.where(lvl < hi, "|mid", "|jumpy")))
        if any("ref" in w for w in gate["weights"].values()):
            ref = interp_ref(te, te[te.id.isin(d.id[m])])
            d["ref"] = d.id.map(ref)
    num, den = np.zeros(len(d)), np.zeros(len(d))
    for g, w in gate["weights"].items():
        sel = m & (grp == g)
        for col, wi in w.items():
            if wi > 0 and col in d.columns:
                x = d[col].values.astype(float)
                ok = sel & ~np.isnan(x)
                num[ok] += wi * x[ok]; den[ok] += wi
    ok = m & (den > 0)
    d.loc[ok, "people"] = num[ok] / den[ok]
    print(f"{kind} gate ({Path(gate_path).name}): {int(ok.sum())}/{int(m.sum())} holes")
    return d


def apply_forecast_gate(d, gate_path):
    """Gated expert for forecast holes: blend weights per (camera group x level of the last released value),
    fitted leave-one-day-out on the 4-day validation bank (scripts/expert.py). Level uses only released rows."""
    gate = json.loads(Path(gate_path).read_text())
    _, te, _ = load()
    rel = te[te.id.isna()]
    W = {r: g.pivot_table(index="minute_of_day", columns="unit", values="people") for r, g in rel.groupby("recording")}
    H = te[te.id.notna() & (te.kind == "forecast")].set_index("id")
    ref = {}
    for (r, now, c), g in H.groupby(["recording", "now_minute_of_day", "unit"]):
        s = W[r][c].loc[now - 5:now].dropna() if c in W[r].columns else pd.Series(dtype=float)
        for i in g.index:
            ref[i] = s.iloc[-1] if len(s) else np.nan
    lo, hi = gate["level_edges"]
    m = d.kind == "forecast"
    n_gated = 0
    for i in d.index[m]:
        hid = d.at[i, "id"]
        rv = ref.get(hid, np.nan)
        if np.isnan(rv):
            continue
        grp = "I-M" if H.at[hid, "unit"] in {f"cam_{c}" for c in "IJKLM"} else "A-H"
        w = gate["weights"].get(f"{grp}|{'lo' if rv < lo else 'mid' if rv < hi else 'hi'}", gate["weights"]["default"])
        num = den = 0.0
        for col, wi in w.items():
            x = d.at[i, col] if col in d.columns else np.nan
            if wi > 0 and not np.isnan(x):
                num += wi * x; den += wi
        if den > 0:
            d.at[i, "people"] = num / den
            n_gated += 1
    print(f"forecast gate ({gate_path.name}): {n_gated}/{int(m.sum())} holes")
    return d


def stage_check(cfg):
    path = SUB / f"{cfg['name']}.csv"
    s = pd.read_csv(path)
    ss = pd.read_csv(RAW / "sample_submission.csv")
    te = pd.read_csv(RAW / "test.csv")
    assert list(s.columns) == ["id", "people"], s.columns
    assert len(s) == len(ss) and s.id.is_unique and set(s.id) == set(ss.id), "ids do not match sample_submission"
    assert np.isfinite(s.people).all() and (s.people >= 0).all(), "non-finite or negative values"
    kind = te[te.id.notna()].set_index("id").kind
    summ = s.set_index("id").people.groupby(kind).describe()[["count", "mean", "min", "max"]].round(2)
    print(f"check OK: {path}\n{summ}")
    (ROOT / "models" / cfg["name"] / "check.json").write_text(json.dumps({"file": str(path), "ok": True}))


# ------------------------------------------------------------------ stage: submit
def stage_submit(cfg):
    import os
    env = dict(os.environ)
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip())
    stage_check(cfg)
    cmd = [sys.executable, "-m", "kaggle", "competitions", "submit", env["KAGGLE_COMPETITION"],
           "-f", str(SUB / f"{cfg['name']}.csv"), "-m", cfg["submit"]["message"]]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
