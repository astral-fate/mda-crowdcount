"""Shared loading / reshaping helpers."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# MDA_RAW points the whole pipeline at a replica test (scripts/make_replica.py); default = the real data
RAW = Path(os.environ["MDA_RAW"]) if os.environ.get("MDA_RAW") else ROOT / "data" / "raw"
SUB = RAW.parent / "submissions" if os.environ.get("MDA_RAW") else ROOT / "submissions"
TRAIN_CAMS = [f"cam_{c}" for c in "ABCDEFGH"]

# GPU backend for TabPFN / Chronos jobs: "local" (scripts/local_gpu.py, default since Modal credits ran out on
# 2026-11-02) or "modal" (modal_app/*). Both read and write the same payload / prediction formats.
GPU = os.environ.get("MDA_GPU", "local")
_MODAL = {"tabpfn": "modal_app/tabpfn_hidden.py", "chronos_ft": "modal_app/chronos_ft.py",
          "chronos_impute": "modal_app/chronos_impute.py", "imputer_ft": "modal_app/chronos_impute_ft.py",
          "chronos_predict": "modal_app/chronos_predict.py"}


def gpu_cmd(job, payload, out, **kw):
    """command list for a GPU job on the configured backend; kw become --key value flags."""
    import sys
    flags = [x for k, v in kw.items() for x in (f"--{k}", str(v))]
    if GPU == "modal":
        return [sys.executable, "-m", "modal", "run", _MODAL[job], "--payload", str(payload), "--out", str(out)] + flags
    return [sys.executable, str(ROOT / "scripts" / "local_gpu.py"), job, "--payload", str(payload), "--out", str(out)] + flags
ALL_CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]


def load():
    tr = pd.read_csv(RAW / "train.csv")
    te = pd.read_csv(RAW / "test.csv")
    rec = pd.read_csv(RAW / "recordings.csv")
    return tr, te, rec


def wide(df, rec):
    """recording -> DataFrame indexed by minute_of_day (full span), columns = cams."""
    out = {}
    for r, g in df.groupby("recording"):
        row = rec[rec.recording == r].iloc[0]
        h0, m0 = map(int, row["first"].split(":"))
        h1, m1 = map(int, row["last"].split(":"))
        idx = np.arange(h0 * 60 + m0, h1 * 60 + m1 + 1)
        w = g.pivot_table(index="minute_of_day", columns="unit", values="people", aggfunc="mean")
        out[r] = w.reindex(idx)
    return out


def last_valid(s: np.ndarray, t_idx: int, max_back: int = 10_000):
    """value and age of last non-NaN entry at or before t_idx."""
    lo = max(0, t_idx - max_back)
    seg = s[lo : t_idx + 1]
    ok = np.where(~np.isnan(seg))[0]
    if len(ok) == 0:
        return np.nan, np.nan
    j = ok[-1]
    return seg[j], len(seg) - 1 - j


def plaza_profile(wides: dict, cams=TRAIN_CAMS):
    """mean normalised log-level of the plaza per minute_of_day (smoothed)."""
    frames = []
    for r, w in wides.items():
        lw = np.log1p(w[[c for c in cams if c in w.columns]])
        frames.append(lw)
    allw = pd.concat(frames)
    cam_mean = allw.mean()
    norm = (allw - cam_mean).mean(axis=1)
    prof = norm.groupby(level=0).mean()
    prof = prof.reindex(np.arange(0, 1440)).interpolate(limit_area="inside")
    prof = prof.rolling(7, center=True, min_periods=1).mean()
    return prof.ffill().bfill()
