"""G73 (2026-11-20): the other two new zero-shot forecasters, same harness as G72 (experiments/exp_timesfm3_fc.py: same
tasks, same inputs, same scoring), each as the TimesFM member of v22fm's zero-shot slot.
  Timestral-209M (Mistral, Jul 2026; github.com/mistralai/timestral; weights Modified MIT with a revenue cap)
      library: pip install --no-deps --target .lib_timestral git+https://github.com/mistralai/timestral
  t0-gamma (The Forecasting Company, Oct-Nov 2026; tfc-t0 0.6.1; public weights)
      library: pip install --no-deps --target .lib_t0 tfc-t0 jaxtyping wadler_lindig rotary-embedding-torch
Variants per model: <m>u = own history only (TimesFM-2.5's input); <m>c = + other cameras up to `now` (past-only,
>= 25% coverage) + prayer clock (known future), built by exp_timesfm3_fc.inputs.
PRE-REGISTERED (written before running): candidate = the best of {tsu, tsc, t0u, t0c} REPLACING timesfm in v22fm's
slot; bar as G72: beat v22fm by > 0.01 on the 8-fold mean (A-F + Fri18 + Sat19) AND in >= 6/8 folds incl. both
test-day folds. Reported only: alone, added as a 4th slot member, all new models averaged into the slot.
  python experiments/exp_newfm_fc.py run tsu|tsc|t0u|t0c
  python experiments/exp_newfm_fc.py score
"""
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import exp_timesfm3_fc as G72  # noqa: E402

C, H, FOLDS = G72.C, G72.H, G72.FOLDS
NEW = ["tsu", "tsc", "t0u", "t0c"]


def load(model):
    import torch
    if model == "ts":
        sys.path.insert(0, str(ROOT / ".lib_timestral"))
        from timestral import TimestralForecaster
        f = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cuda")

        def predict(ctx, po, pf):  # ctx (B, T), po (B, Cp, T) | None, pf (B, 2, T+H) | None
            fc = f.forecast(ctx[:, None, :], prediction_length=H, past_covariates=po, known_covariates=pf)
            med = fc.median
            med = med.float().cpu().numpy() if hasattr(med, "cpu") else np.asarray(med)
            return med[:, 0, :H]
        return predict
    sys.path.insert(0, str(ROOT / ".lib_t0"))
    from t0 import T0Forecaster
    m = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").to("cuda").eval()

    def predict(ctx, po, pf):  # other cameras = extra context variates forecast jointly; keep the target row
        x = ctx[:, None, :] if po is None else np.concatenate([ctx[:, None, :], po], axis=1)
        B, V, T = x.shape
        kw = dict(horizon=H, quantile_levels=[0.5], trim_leading_missing=True, symmetric_averaging=True,
                  clip_nonnegative=True)
        with torch.inference_mode():
            if V == 1:
                out = m.predict(torch.tensor(x[:, 0], device="cuda"), **(kw | ({} if pf is None else
                                {"future_covariates": torch.tensor(pf, device="cuda")})))
                return out.median.float().cpu().numpy().reshape(B, H)
            from t0 import TimeSeries
            batch = TimeSeries.batch([TimeSeries.from_array(torch.tensor(x[i:i + 1], device="cuda"),
                                                            torch.tensor(pf[i:i + 1], device="cuda"))
                                      for i in range(B)])
            out = m.predict(batch, context_length=T, **kw)
            med = out.median.float().cpu().numpy().reshape(B, V, H)
            return med[:, 0]
    return predict


def run(variant):
    predict = load(variant[:2])
    for suf, fname in G72.FILES.items():
        out = C / f"fm_{variant}{suf}.pkl"
        if out.exists():
            print("exists, skip", out.name, flush=True)
            continue
        P = pickle.load(open(C / fname, "rb"))
        res, t0 = {}, time.time()
        for day, tasks in P.items():
            ctx, po, pf = G72.inputs(tasks, day, "t3u" if variant.endswith("u") else "t3c")
            groups = defaultdict(list)  # a batch needs one context length and one channel count
            for i in range(len(ctx)):
                groups[(len(ctx[i]), -1 if po[i] is None else po[i].shape[0])].append(i)
            preds = [None] * len(ctx)
            for (L, nc), idx in groups.items():
                for j in range(0, len(idx), 32):
                    part = idx[j:j + 32]
                    X = np.stack([ctx[i] for i in part])
                    PO = None if nc < 0 else np.stack([po[i] for i in part])
                    PF = None if pf[part[0]] is None else np.stack([pf[i] for i in part])
                    for i, p in zip(part, predict(X, PO, PF)):
                        preds[i] = np.clip(np.asarray(p, float).reshape(-1)[:H], 0, None)
            res[day] = {"zero": {t[0]: [float(v) for v in p] for t, p in zip(tasks, preds)}, "ft": {}}
            print(variant, day, len(tasks), "tasks", f"{time.time() - t0:.0f}s", flush=True)
        pickle.dump(res, open(out, "wb"), protocol=4)
        print("wrote", out.name, flush=True)


def score():
    b = pd.read_pickle(C / "bank_v2.pkl")
    b = b[(b.kind == "forecast") & b["copy"].isin(FOLDS)].dropna(subset=["y", "ref"]).copy()
    b["now"] = b.now.astype(int); b["h"] = b.h.astype(int)
    for v in NEW + ["t3u", "t3c"]:
        name = v if v in NEW else f"timesfm3{v[-1]}"
        f = [C / f"fm_{name}.pkl", C / f"fm_{name}_replica.pkl"]
        b = b.merge(G72.long(f, v), on=["copy", "now", "cam", "h"], how="left")
        print(f"{v} coverage {b[v].notna().mean():.3f}")
        b[v] = b[v].fillna(b.timesfm)
    base = lambda zs: 0.10 * b.gbm + 0.125 * b.chronos + 0.375 * zs + 0.40 * b.tabpfn_v2  # noqa: E731
    V = {"v22fm": base(b[["chronos_zs", "timesfm", "moirai"]].mean(1)), "tfm25_alone": b.timesfm}
    for v in NEW + ["t3c"]:
        V[f"rep_{v}"] = base(b[["chronos_zs", v, "moirai"]].mean(1))
        V[f"add_{v}"] = base(b[["chronos_zs", "timesfm", "moirai", v]].mean(1))
        V[f"{v}_alone"] = b[v]
    V["all_new"] = base(b[["chronos_zs", "timesfm", "moirai", "t3c", "tsc", "t0c"]].mean(1))
    rows = []
    for copy, g in b.groupby("copy"):
        den = np.abs(g.ref - g.y).sum()
        rows.append({"fold": copy, **{k: float(np.abs(x[g.index] - g.y).sum() / den) for k, x in V.items()}})
    R = pd.DataFrame(rows).set_index("fold").loc[FOLDS]
    pd.set_option("display.width", 300)
    show = ["v22fm"] + [f"rep_{v}" for v in NEW + ["t3c"]] + ["add_tsc", "add_t0c", "all_new"]
    print(R[show].round(4).to_string())
    mean = R.mean()
    print(mean.round(4).to_string())
    best = min([f"rep_{v}" for v in NEW], key=lambda k: mean[k])
    dlt, w = mean[best] - mean.v22fm, int((R[best] < R.v22fm).sum())
    td = bool((R.loc[FOLDS[-2:], best] < R.loc[FOLDS[-2:], "v22fm"]).all())
    print(f"VERDICT G73 best={best} vs v22fm {dlt:+.4f}, better in {w}/8 folds, both test-day folds: {td} -> "
          + ("PASS" if dlt < -0.01 and w >= 6 and td else "FAIL") + " (bar: < -0.01, >= 6/8, both test days)")
    R.to_csv(ROOT / "logs" / "newfm_fc.csv")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "score": score}[sys.argv[1]]()
