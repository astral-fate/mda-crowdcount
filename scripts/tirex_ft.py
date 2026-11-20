"""Fine-tune TiRex (NX-AI, 35M xLSTM) on our crowd series, the same way as the fine-tuned Chronos-2.

Fold-safe: per test-day fold it trains only on that fold's training series (data/cache/chronos_ft_payload_mixup.pkl,
TSMixup included), then forecasts the fold's eval tasks (validation) and test tasks (real forecast holes) from each
task's history (no row after `now`). Loss: quantile (pinball) loss on the next 15 minutes, scaled per window.

  python scripts/tirex_ft.py [--steps 1000 --lr 3e-5 --batch 32 --seed 0] [--out data/cache/fm_tirex_ft.pkl]
  python scripts/tirex_ft.py --eval data/cache/fm_tirex_ft.pkl     -> validation score next to fine-tuned Chronos

Output has the fm_forecast format {day: {"zero": {}, "ft": {key: (15,) median}}}.
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data" / "cache"
H, MAX_CTX, MIN_PAST = 15, 512, 30


def tokens(h):
    """history -> left-padded to whole 32-minute patches (at most MAX_CTX), with no fully-empty leading patch:
    a leading all-NaN patch makes TiRex's backward pass return NaN gradients (checked 2026-11-03)."""
    h = np.asarray(h, "float32")[-MAX_CTX:]
    x = np.concatenate([np.full(-len(h) % 32, np.nan, "float32"), h])
    while len(x) > 32 and np.isnan(x[:32]).all():
        x = x[32:]
    return x


def windows(series, rng, n):
    """n random (context, future) windows with the same number of patches k (1..16, random per batch)."""
    k = int(rng.integers(1, MAX_CTX // 32 + 1))
    lens = np.array([len(s) for s in series], float)
    p = np.clip(lens - max(MIN_PAST, 32 * (k - 1) + 1) - H + 1, 0, None)
    if p.sum() == 0:
        return windows(series, rng, n)
    p /= p.sum()
    ctx, fut = [], []
    while len(ctx) < n:
        s = series[rng.choice(len(series), p=p)]
        t = int(rng.integers(max(MIN_PAST, 32 * (k - 1) + 1), len(s) - H + 1))
        c, f = s[max(0, t - 32 * k):t], s[t:t + H]
        c = np.concatenate([np.full(32 * k - len(c), np.nan, "float32"), c])
        if np.isnan(f).all() or np.isnan(c[-MIN_PAST:]).mean() > 0.5 or np.isnan(c[:32]).all():
            continue
        ctx.append(c); fut.append(f)
    return torch.tensor(np.stack(ctx)), torch.tensor(np.stack(fut))


def fwd(model, ctx):
    """quantiles (b, 9, 32) for the next patch from a (b, 32k) context. Skips the library's left-padding to
    2048 minutes (64 sequential sLSTM steps), which made one training step take ~18 s; MAX_CTX=512 -> <=16 steps."""
    tok, st = model.tokenizer.input_transform(ctx)
    return model.tokenizer.output_transform(model._forward_model_tokenized(tok)[:, :, -1:, :], st)


def predict(model, tasks, bs=64):
    out, groups = {}, {}
    for t in tasks:
        x = tokens(t["target"]); groups.setdefault(len(x), []).append((t["key"], x))
    for L, items in groups.items():
        for i in range(0, len(items), bs):
            part = items[i:i + bs]
            with torch.no_grad():
                q = fwd(model, torch.tensor(np.stack([x for _, x in part]), device="cuda"))
            med = q[:, model.config.quantiles.index(0.5), :H].float().cpu().numpy()
            for (key, _), m in zip(part, med):
                out[key] = [max(float(v), 0.0) for v in m]
    return out


def train_fold(d, steps, lr, batch, seed):
    from tirex import load_model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_model("NX-AI/TiRex", device="cuda", backend="torch")
    series = [np.asarray(s["target"], "float32") for s in d["train"] if len(s["target"]) >= MIN_PAST + H]
    qs = torch.tensor(model.config.quantiles, device="cuda")[None, :, None]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (1 - s / max(steps, 1)))
    model.train()
    t0, run = time.time(), []
    for step in range(steps):
        ctx, fut = windows(series, rng, batch)
        ctx, fut = ctx.cuda(), fut.cuda()
        q = fwd(model, ctx)[..., :H]  # (b, quantiles, H)
        scale = torch.nan_to_num(ctx[:, -60:].abs().nanmean(1, keepdim=True), nan=1.0).clamp(min=1.0)[:, None]
        ok = ~torch.isnan(fut)[:, None, :].expand_as(q)
        e = (torch.nan_to_num(fut)[:, None, :] - q) / scale
        loss = (torch.maximum(qs * e, (qs - 1) * e) * ok).sum() / ok.sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        run.append(loss.item())
        if (step + 1) % 100 == 0:
            print(f"  step {step + 1}/{steps} loss {np.mean(run[-100:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model


def evaluate(path):
    import pandas as pd
    R = pickle.load(open(path, "rb"))
    b = pd.read_pickle(C / "bank.pkl")
    g = b[(b.kind == "forecast") & b.day.isin(list(R))].copy()
    g["tirex_ft"] = [R[x.day]["ft"].get(("eval", x.day, int(x.now), x.cam), [np.nan] * H)[int(x.h) - 1]
                     for x in g.itertuples()]
    g = g.dropna(subset=["tirex_ft", "chronos"])
    S = lambda p, m=None: round(float(np.abs(p - g.y)[m].sum() / g.refabs[m].sum()) if m is not None
                                else float(np.abs(p - g.y).sum() / g.refabs.sum()), 4)
    print("rows", len(g), "| last value 1.0 | TiRex fine-tuned", S(g.tirex_ft), "| Chronos fine-tuned", S(g.chronos),
          "| 50/50", S((g.tirex_ft + g.chronos) / 2))
    for day in R:
        m = (g.day == day).values
        print(" ", day, "TiRex-ft", S(g.tirex_ft, m), "Chronos-ft", S(g.chronos, m), "50/50", S((g.tirex_ft + g.chronos) / 2, m))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(C / "fm_tirex_ft.pkl"))
    ap.add_argument("--eval")
    a = ap.parse_args()
    if a.eval:
        evaluate(a.eval)
    else:
        P = pickle.load(open(C / "chronos_ft_payload_mixup.pkl", "rb"))
        res = {}
        for fold, d in P.items():
            print(fold, len(d["train"]), "training series", flush=True)
            m = train_fold(d, a.steps, a.lr, a.batch, a.seed)
            res[fold] = {"zero": {}, "ft": predict(m, d["eval"] + d["test"])}
            if a.steps == 0:
                res[fold]["zero"] = res[fold]["ft"]
            del m; torch.cuda.empty_cache()
        pickle.dump(res, open(a.out, "wb"), protocol=4)
        print("wrote", a.out)
        evaluate(a.out)
