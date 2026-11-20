"""Zero-shot forecasts from other pretrained time-series foundation models on the SAME tasks as Chronos-2.

Runs in the separate Python 3.11 env (.venv_fm: timesfm, uni2ts, torch cu121):
  .venv_fm/Scripts/python scripts/fm_forecast.py timesfm   -> data/cache/fm_timesfm.pkl
  .venv_fm/Scripts/python scripts/fm_forecast.py moirai    -> data/cache/fm_moirai.pkl
Input: data/cache/fm_tasks.pkl (lists exported from chronos_ft_payload_mixup.pkl) (per test day: "eval" = validation tasks, "test" = real forecast holes;
each task's target = the camera's released history up to `now`, no row after now). Output has the Chronos prediction
format {day: {"zero": {key: (15,) median}}} so the pipeline's chronos stage can read it (chronos.use: zero).
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = int(os.environ.get("FM_H", 15))  # 20 for gap filling (gaps are 5-20 minutes)


def history(t):
    y = np.asarray(t[1], dtype="float32")
    if np.isnan(y).any():  # fill the few unreleased minutes inside the history (linear, edges held)
        idx = np.arange(len(y)); ok = ~np.isnan(y)
        y = np.interp(idx, idx[ok], y[ok]).astype("float32")
    return y


def run_timesfm(series):
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, infer_is_positive=True,
                                     fix_quantile_crossing=True, per_core_batch_size=32))
    out = []
    for i in range(0, len(series), 64):
        point, q = m.forecast(horizon=H, inputs=series[i:i + 64])
        out += list(q[:, :H, 5])  # quantile head: index 0 = mean, 1..9 = deciles 0.1..0.9 -> 5 = median
    return out


def run_moirai(series):
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    mod = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    out = []
    for L in sorted({len(s) for s in series}):  # one context length per batch
        idx = [i for i, s in enumerate(series) if len(s) == L]
        m = Moirai2Forecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                            context_length=L, module=mod)
        for j in range(0, len(idx), 64):
            part = idx[j:j + 64]
            q = m.predict([series[i][:, None] for i in part])  # (batch, quantiles, H)
            med = np.asarray(q)[:, q.shape[1] // 2, :H]
            for i, v in zip(part, med):
                out.append((i, v.reshape(-1)))
    out.sort(key=lambda x: x[0])
    return [v for _, v in out]


def run_gluonts(series, kind):
    """Moirai 1.1 large / Moirai-MoE base through the GluonTS predictor (sample paths -> median)."""
    import pandas as pd
    from gluonts.dataset.common import ListDataset
    if kind == "moirai_large":
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        model = MoiraiForecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                               context_length=512, patch_size=32, num_samples=100,
                               module=MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-large"))
    else:
        from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
        model = MoiraiMoEForecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                                  context_length=512, patch_size=16, num_samples=100,
                                  module=MoiraiMoEModule.from_pretrained("Salesforce/moirai-moe-1.0-R-base"))
    ds = ListDataset([{"start": pd.Period("2026-01-01 00:00", freq="min"), "target": s} for s in series], freq="min")
    return [np.median(f.samples, axis=0)[:H] for f in model.create_predictor(batch_size=32).predict(ds)]


def run_bolt(series):
    """Chronos-Bolt base (main Python env: chronos-forecasting)."""
    import torch
    from chronos import BaseChronosPipeline
    p = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", torch_dtype=torch.float32)
    out = []
    for i in range(0, len(series), 64):
        q, _ = p.predict_quantiles([torch.tensor(s) for s in series[i:i + 64]], prediction_length=H, quantile_levels=[0.5])
        out += list(q[..., 0].cpu().numpy())
    return out


def run_chronos2(series):
    """zero-shot Chronos-2 (main Python env)."""
    from chronos import Chronos2Pipeline
    p = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    out = []
    for i in range(0, len(series), 64):
        q, _ = p.predict_quantiles([{"target": s} for s in series[i:i + 64]], prediction_length=H, quantile_levels=[0.5])
        out += [qi[..., 0].float().cpu().numpy().reshape(-1) for qi in q]
    return out


def run_tirex(series):
    """TiRex (NX-AI, xLSTM; main Python env: tirex-ts). Quantiles 0.1..0.9 -> index 4 = median."""
    import torch
    from tirex import load_model
    m = load_model("NX-AI/TiRex", device="cuda")
    out = []
    for s in series:  # contexts differ in length; one at a time keeps it simple (fast enough)
        q, _ = m.forecast(context=torch.tensor(s)[None], prediction_length=H)
        out.append(q[0, :, 4].cpu().numpy())
    return out


def run_toto(series):
    """Toto Open Base 1.0 (Datadog; env .venv_toto: toto-ts, torch 2.7 cu126). 64 sample paths -> median."""
    import torch
    from toto.data.util.dataset import MaskedTimeseries
    from toto.inference.forecaster import TotoForecaster
    from toto.model.toto import Toto
    model = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").to("cuda")
    model.eval()
    fc = TotoForecaster(model.model)
    out = []
    for s in series:
        x = torch.tensor(s, dtype=torch.float32, device="cuda")[None]
        inp = MaskedTimeseries(series=x, padding_mask=torch.ones_like(x, dtype=torch.bool),
                               id_mask=torch.zeros_like(x, dtype=torch.int),
                               timestamp_seconds=(torch.arange(x.shape[-1], device="cuda") * 60)[None],
                               time_interval_seconds=torch.full((1,), 60, device="cuda"))
        with torch.inference_mode():
            f = fc.forecast(inp, prediction_length=H, num_samples=64, samples_per_batch=64)
        out.append(f.median[0, :H].float().cpu().numpy())
    return out


RUNNERS = {"toto": run_toto, "tirex": run_tirex, "chronos_zs": run_chronos2, "timesfm": run_timesfm, "moirai": run_moirai, "bolt": run_bolt,
           "moirai_large": lambda s: run_gluonts(s, "moirai_large"), "moirai_moe": lambda s: run_gluonts(s, "moirai_moe")}


if __name__ == "__main__":
    name = sys.argv[1]
    P = pickle.load(open(ROOT / "data" / "cache" / (sys.argv[2] if len(sys.argv) > 2 else "fm_tasks.pkl"), "rb"))  # plain lists
    res = {}
    for day, tasks in P.items():
        series = [history(t) for t in tasks]
        preds = RUNNERS[name](series)
        res[day] = {"zero": {t[0]: [max(float(v), 0.0) for v in np.asarray(p).reshape(-1)] for t, p in zip(tasks, preds)},
                    "ft": {}}
        print(day, name, len(tasks), "tasks", flush=True)
    out = ROOT / "data" / "cache" / (f"fm_{name}.pkl" if len(sys.argv) < 4 else sys.argv[3])
    pickle.dump(res, open(out, "wb"), protocol=4)
    print("wrote", out)
