"""Moirai-2 small with the prayer-time features as known covariates, zero-shot and fine-tuned.

Runs in .venv_fm (uni2ts). Input: data/cache/moirai_cov_payload.pkl (plain lists, exported from
chronos_ft_payload_mixup.pkl: per test-day fold the training series and the eval + test forecast tasks, each with
pr_since / pr_until / pr_near over the history and the next 15 minutes). Fold-safe like the fine-tuned Chronos-2.

  .venv_fm/Scripts/python scripts/moirai_cov.py --steps 0 [--nocov]        -> zero-shot (with / without covariates)
  .venv_fm/Scripts/python scripts/moirai_cov.py --steps 1000 [--lr 5e-5]   -> fine-tuned
Output {day: {"zero": {}, "ft": {key: (15,) median}}} in data/cache/ (name from --out). Score with
  python scripts/moirai_cov.py --eval data/cache/<file>     (main env; needs pandas bank)
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data" / "cache"
H, CTX, MIN_PAST = 15, 512, 30


def build(cov, ctx=CTX):
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    mod = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    return Moirai2Forecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=3 if cov else 0,
                           past_feat_dynamic_real_dim=0, context_length=ctx, module=mod).to("cuda")


def causal_mean_impute(y):
    y = np.asarray(y, "float32").copy()
    ok = ~np.isnan(y)
    if not ok.any():
        return np.zeros_like(y)
    cs, cn = np.cumsum(np.where(ok, y, 0)), np.cumsum(ok)
    mean = np.where(cn > 0, cs / np.maximum(cn, 1), y[ok][0])
    y[~ok] = mean[~ok]
    return y


def batch(items, cov):
    """items: (history (T,), covariates (3, T + H)) -> forward() tensors, left-padded to CTX."""
    import torch
    n = len(items)
    tgt = np.zeros((n, CTX, 1), "float32"); obs = np.zeros((n, CTX, 1), bool); pad = np.ones((n, CTX), bool)
    fdr = np.zeros((n, CTX + H, 3), "float32"); fobs = np.zeros((n, CTX + H, 3), bool)
    for i, (y, x) in enumerate(items):
        y = np.asarray(y, "float32")[-CTX:]
        T = len(y)
        ok = ~np.isnan(y)
        yi = causal_mean_impute(y)  # as uni2ts predict(): gaps -> mean of the values so far; pad -> first value
        tgt[i, :, 0] = yi[0]; tgt[i, CTX - T:, 0] = yi; obs[i, CTX - T:, 0] = ok; pad[i, CTX - T:] = False
        x = np.asarray(x, "float32")[:, -(T + H):].T  # (T + H, 3)
        x = np.nan_to_num(x)
        fdr[i] = x[0]; fdr[i, CTX - T:] = x; fobs[i, CTX - T:] = True
    t = lambda a, dt: torch.tensor(a, device="cuda", dtype=dt)
    kw = dict(past_target=t(tgt, torch.float32), past_observed_target=t(obs, torch.bool), past_is_pad=t(pad, torch.bool))
    if cov:
        kw.update(feat_dynamic_real=t(fdr, torch.float32), observed_feat_dynamic_real=t(fobs, torch.bool))
    return kw


def quantiles(model, kw):
    q = model(**kw)  # (b, quantiles, H) or (b, quantiles, H, 1)
    return q.reshape(q.shape[0], q.shape[1], -1)[..., :H]


def predict(model, tasks, cov, bs=64):
    import torch
    out = {}
    model.eval()
    for i in range(0, len(tasks), bs):
        part = tasks[i:i + bs]
        items = [(y, np.concatenate([np.asarray(pc, "float32"), np.asarray(fc, "float32")], 1)) for _, y, pc, fc in part]
        with torch.no_grad():
            q = quantiles(model, batch(items, cov))[:, 4].float().cpu().numpy()
        for (key, *_), m in zip(part, q):
            out[tuple(key)] = [max(float(v), 0.0) for v in m]
    return out


def windows(train, rng, n):
    lens = np.array([len(y) for y, _ in train], float)
    p = np.clip(lens - MIN_PAST - H + 1, 0, None); p /= p.sum()
    items, fut = [], []
    while len(items) < n:
        y, x = train[rng.choice(len(train), p=p)]
        t = int(rng.integers(MIN_PAST, len(y) - H + 1))
        lo = max(0, t - int(rng.integers(MIN_PAST, CTX + 1)))  # random context length, like the real tasks
        h, f = np.asarray(y[lo:t], "float32"), np.asarray(y[t:t + H], "float32")
        if np.isnan(f).all() or np.isnan(h[-MIN_PAST:]).mean() > 0.5:
            continue
        items.append((h, np.asarray([c[lo:t + H] for c in x], "float32"))); fut.append(f)
    return items, np.stack(fut)


def finetune(model, train, cov, steps, lr, bsz, seed):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    train = [(np.asarray(y, "float32"), np.asarray(x, "float32")) for y, x in train if len(y) >= MIN_PAST + H]
    qs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], device="cuda")[None, :, None]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (1 - s / max(steps, 1)))
    model.train(); t0, run = time.time(), []
    for step in range(steps):
        items, fut = windows(train, rng, bsz)
        fut = torch.tensor(fut, device="cuda")
        q = quantiles(model, batch(items, cov))
        lvl = np.array([np.nanmean(np.abs(h[-60:])) if np.isfinite(h[-60:]).any() else 1.0 for h, _ in items], "float32")
        scale = torch.tensor(np.maximum(np.nan_to_num(lvl, nan=1.0), 1.0), device="cuda")[:, None, None]
        ok = ~torch.isnan(fut)[:, None, :].expand_as(q)
        e = (torch.nan_to_num(fut)[:, None, :] - q) / scale
        loss = (torch.maximum(qs * e, (qs - 1) * e) * ok).sum() / ok.sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); run.append(loss.item())
        if (step + 1) % 100 == 0:
            print(f"  step {step + 1}/{steps} loss {np.mean(run[-100:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model


def evaluate(path):
    import pandas as pd
    R = pickle.load(open(path, "rb"))
    b = pd.read_pickle(C / "bank.pkl")
    g = b[(b.kind == "forecast") & b.day.isin(list(R))].copy()
    g["m"] = [R[x.day]["ft"].get(("eval", x.day, int(x.now), x.cam), [np.nan] * H)[int(x.h) - 1] for x in g.itertuples()]
    g = g.dropna(subset=["m", "chronos"])
    S = lambda p, k=None: round(float(np.abs(p - g.y)[k].sum() / g.refabs[k].sum()), 4) if k is not None else \
        round(float(np.abs(p - g.y).sum() / g.refabs.sum()), 4)
    print(Path(path).name, "| rows", len(g), "| model", S(g.m), "| Chronos-ft", S(g.chronos), "| 50/50", S((g.m + g.chronos) / 2),
          "| 25/75", S(0.25 * g.m + 0.75 * g.chronos))
    for d in R:
        k = (g.day == d).values
        print("  ", d[:8], "model", S(g.m, k), "Chronos-ft", S(g.chronos, k), "50/50", S((g.m + g.chronos) / 2, k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nocov", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--eval")
    a = ap.parse_args()
    if a.eval:
        evaluate(a.eval)
    else:
        import torch
        cov = not a.nocov
        P = pickle.load(open(C / "moirai_cov_payload.pkl", "rb"))
        res = {}
        for fold, d in P.items():
            m = build(cov)
            if a.steps:
                print(fold, len(d["train"]), "training series", flush=True)
                m = finetune(m, d["train"], cov, a.steps, a.lr, a.batch, a.seed)
            res[fold] = {"zero": {}, "ft": predict(m, d["tasks"], cov)}
            print(fold, "predicted", len(res[fold]["ft"]), "tasks", flush=True)
            del m; torch.cuda.empty_cache()
        out = C / (a.out or f"fm_moirai_{'cov' if cov else 'nocov'}_{'ft' if a.steps else 'zs'}.pkl")
        pickle.dump(res, open(out, "wb"), protocol=4)
        print("wrote", out)
