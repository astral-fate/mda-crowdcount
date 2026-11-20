"""Same-week signal for the hidden camera in TabPFN (test-day folds, every hidden scenario).

The test week is 6-30% busier than the training week, and in each test-day fold the OTHER test day is from the same
week. Variants of TabPFN v2's context (local GPU), all scored as MAE / host-reference MAE:
  base   : as production (training-week days + other test day, log1p target)
  dup3   : the other test day's rows repeated 3x in the context
  week   : extra feature "same_week" (1 = test-week row, 0 = training week); held-out rows get 1
  week3  : both
  python experiments/exp_sameweek_tabpfn.py [hidden|hf]
"""
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

TEST = ("20260918_1100", "20260919_1100")


def tabpfn_fit_predict(Xtr, ytr, Xte, seed=0, cap=10000):
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    import local_gpu
    local_gpu._tokens()
    if len(Xtr) > cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", ignore_pretraining_limits=True,
                                                   random_state=seed)
    m.fit(Xtr, ytr)
    p = np.concatenate([np.asarray(m.predict(Xte[j:j + 1000], output_type="median")) for j in range(0, len(Xte), 1000)])
    del m; torch.cuda.empty_cache()
    return p


def tabicl_fit_predict(Xtr, ytr, Xte, seed=0, cap=10000):
    import torch
    from tabicl import TabICLRegressor
    if len(Xtr) > cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m = TabICLRegressor(device="cuda", random_state=seed)
    m.fit(Xtr, ytr)
    p = np.asarray(m.predict(Xte))
    del m; torch.cuda.empty_cache()
    return p


def tabpfn_ft_fit_predict(Xtr, ytr, Xte, seed=0, cap=10000, **kw):
    """SPIKE (throwaway): TabPFN v2 fine-tuned on this case's own context rows (tabpfn.finetuning)."""
    import time, torch
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNRegressor
    import local_gpu
    local_gpu._tokens()
    if len(Xtr) > cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    args = dict(device="cuda", epochs=30, time_limit=240, learning_rate=1e-5, random_state=seed,
                n_finetune_ctx_plus_query_samples=min(len(Xtr), 4000), save_checkpoint_interval=None,
                model_version=ModelVersion.V2, n_estimators_final_inference=8)
    args.update(kw)
    t0 = time.time()
    m = FinetunedTabPFNRegressor(**args)
    m.fit(Xtr, ytr)
    try:
        p = np.asarray(m.predict(Xte, output_type="median"))
    except TypeError:
        p = np.asarray(m.predict(Xte))
    print(f"    finetune {kw or 'default'}: {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return p


def reference(htr, hte, vis):
    best = (1e18, None, 1)
    for v in vis:
        if hte[f"{v}_x"].notna().mean() < 0.5:
            continue
        raw = np.expm1(htr[f"{v}_x"]); ok = raw.notna()
        if ok.sum() < 50:
            continue
        k = np.median(htr.y[ok]) / max(np.median(raw[ok]), 1e-6)
        er = np.mean(np.abs(k * raw[ok] - htr.y[ok]))
        if er < best[0]:
            best = (er, v, k)
    return (best[2] * np.expm1(hte[f"{best[1]}_x"])).values


def variants(htr, hte, f, other):
    Xtr, ytr, Xte = htr[f].values.astype("float32"), np.log1p(htr.y.values).astype("float32"), hte[f].values.astype("float32")
    sw = (htr["_rec"] == other).values
    out = {"base": (Xtr, ytr, Xte)}
    rep = np.r_[np.arange(len(Xtr)), np.repeat(np.where(sw)[0], 2)]
    out["dup3"] = (Xtr[rep], ytr[rep], Xte)
    Xw, Xtw = np.c_[Xtr, sw.astype("float32")], np.c_[Xte, np.ones(len(Xte), "float32")]
    out["week"] = (Xw, ytr, Xtw)
    out["week3"] = (Xw[rep], ytr[rep], Xtw)
    return out


def cases_hidden():
    import cv2 as C
    from common import TRAIN_CAMS
    from features import hidden_feats
    rows = C.get_rows()
    for (hold, hid, tgt), hte in rows["hid"].items():
        if hold not in TEST:
            continue
        vis = [c for c in TRAIN_CAMS if c not in hid]
        others = [r for r in rows["recs"] if r != hold]
        htr = pd.concat([rows["hid"][(r, hid, tgt)].assign(_rec=r) for r in others if (r, hid, tgt) in rows["hid"]])
        yield (hold, hid, tgt), vis, htr, hte, hidden_feats(vis), [o for o in TEST if o != hold][0]


def main(kind="hidden"):
    """kind: hidden = TabPFN context variants; tabicl = TabICL vs TabPFN (base and week-flag contexts), hidden kind."""
    assert kind in ("hidden", "tabicl", "share", "ft", "ft2")
    acc, t0, rows = {}, time.time(), []
    for key, vis, htr, hte, f, other in cases_hidden():
        ref = reference(htr, hte, vis)
        y = hte.y.values; ok = ~np.isnan(ref)
        in_ctx = (htr._rec == other).any()
        V = variants(htr, hte, f, other)
        if kind == "tabicl":
            V = {"tabpfn": V["base"], "tabicl": V["base"], "tabicl_week": V["week"]}
        if kind == "ft":  # SPIKE: fine-tuned TabPFN vs plain, same context
            V = {"base": V["base"], "ft": V["base"], "ft_mae": V["base"]}
        if kind == "ft2":  # SPIKE 2: real training budget (ft spike 1 = ~30 steps total: one chunk per epoch)
            V = {"base": V["base"], "ft2": V["base"]}
        if kind == "share":  # target = log share of the visible-camera total (cancels a busier week), lit review idea
            tot = lambda d: np.log1p(np.nansum(np.expm1(d[[f"{v}_x" for v in vis]].values), axis=1))
            ttr, tte = tot(htr), tot(hte)
            Xtr, ytr, Xte = V["base"]
            V = {"base": V["base"], "share": (Xtr, (ytr - ttr).astype("float32"), Xte),
                 "share_week": (V["week"][0], (ytr - ttr).astype("float32"), V["week"][2])}
            offs = {"share": tte, "share_week": tte}
        preds = {}
        for name, (Xtr, ytr, Xte) in V.items():
            fn = tabicl_fit_predict if name.startswith("tabicl") else tabpfn_fit_predict
            if name == "ft":
                lp = tabpfn_ft_fit_predict(Xtr, ytr, Xte)
            elif name == "ft2":
                lp = tabpfn_ft_fit_predict(Xtr, ytr, Xte, epochs=100, learning_rate=5e-5, time_limit=300,
                                           n_finetune_ctx_plus_query_samples=512, mae_loss_weight=1.0,
                                           mse_loss_weight=0.0)
            elif name == "ft_mae":
                lp = tabpfn_ft_fit_predict(Xtr, ytr, Xte, mae_loss_weight=1.0, mse_loss_weight=0.0)
            else:
                lp = fn(Xtr, ytr, Xte)
            if kind == "share" and name in offs:
                lp = lp + offs[name]
            preds[name] = p = np.expm1(lp)
        if kind == "share":
            preds["base+share"] = (preds["base"] + preds["share"]) / 2
        if kind == "tabicl":
            preds["tabpfn+tabicl"] = (preds["tabpfn"] + preds["tabicl"]) / 2
        for name, p in preds.items():
            real = key[2] in ("cam_B", "cam_G", "cam_D")
            for grp in ["all", f"fold {key[0][:8]}"] + (["real B/G/D"] if real else ["other cams"]):
                a = acc.setdefault(grp, {}).setdefault(name, [0, 0])
                a[0] += np.abs(p[ok] - y[ok]).sum(); a[1] += np.abs(ref[ok] - y[ok]).sum()
            rows.append((key[0][:8], key[2], name, round(float(np.abs(p[ok] - y[ok]).sum() / np.abs(ref[ok] - y[ok]).sum()), 4)))
        print(key, "other test day in context:", bool(in_ctx), f"({time.time() - t0:.0f}s)", flush=True)
    print()
    for grp, d in acc.items():
        print(f"{grp:12s}", {n: round(a / b, 4) for n, (a, b) in d.items()})
    pd.DataFrame(rows, columns=["fold", "cam", "variant", "score"]).to_csv(ROOT / "logs" / f"sameweek_{kind}.csv", index=False)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["hidden"]))
