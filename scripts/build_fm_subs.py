"""Foundation-model submissions (follow-ups to v22fm, public 0.723).

Forecasters (zero-shot unless noted), all on the same tasks: fine-tuned Chronos-2 (4 seeds), zero-shot Chronos-2,
Chronos-Bolt base, TimesFM-2.5, Moirai-2 small, Moirai-1.1 large, Moirai-MoE base (scripts/fm_forecast.py).
  FM4 = mean of fine-tuned Chronos, zero-shot Chronos, TimesFM, Moirai-2   (= v22fm)
  FM7 = mean of all seven
Hidden-future FM expert: the hidden camera's level at `now` (host-style reference: best training-day visible camera,
scaled; value at now) x the forecasters' predicted relative change of the VISIBLE cameras from now to now + h
(median over cameras). Uses no row after now.

  python scripts/build_fm_subs.py check   -> bank sanity check of the hidden-future expert (test-day folds)
  python scripts/build_fm_subs.py build   -> data/preds/v23*/, configs/v23*.yaml, submissions/v23*.csv
"""
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data" / "cache"
CH = [C / "chronos_ft_pred_mixup.pkl"] + [C / f"chronos_ft_pred_mixup_s{i}.pkl" for i in (1, 2, 3)]
FM4 = [("ft", CH, "ft"), ("zs", CH, "zero"), ("timesfm", [C / "fm_timesfm.pkl"], "zero"), ("moirai", [C / "fm_moirai.pkl"], "zero")]
FM7 = FM4 + [("bolt", [C / "fm_bolt.pkl"], "zero"), ("moirai_large", [C / "fm_moirai_large.pkl"], "zero"),
             ("moirai_moe", [C / "fm_moirai_moe.pkl"], "zero")]


def paths(part, models):
    """{(day, now, cam): (15,) mean over models} and the task's last value, for 'eval' or 'test' tasks."""
    per = []
    for _, files, use in models:
        L = {}
        for f in files:
            for day, res in pickle.load(open(f, "rb")).items():
                for k, m in res[use].items():
                    if k[0] == part:
                        L.setdefault((k[1], int(k[2]), k[3]), []).append(np.maximum(np.asarray(m, float)[:15], 0))
        per.append({k: np.mean(v, axis=0) for k, v in L.items()})
    keys = set.intersection(*[set(p) for p in per])
    return {k: np.mean([p[k] for p in per], axis=0) for k in keys}


def last_values(part):
    tasks = pickle.load(open(C / "fm_tasks.pkl", "rb"))
    out = {}
    for day, ts in tasks.items():
        for key, tgt in ts:
            if key[0] == part:
                y = np.asarray(tgt, float); y = y[~np.isnan(y)]
                out[(key[1], int(key[2]), key[3])] = float(np.mean(y[-3:]))  # 3-min mean: less minute noise
    return out


def change(F, last, day, now):
    """median over visible cameras of forecast / level at now, per horizon 1..15 (None if no camera)."""
    r = [F[k] / max(last[k], 1.0) for k in F if k[0] == day and k[1] == now and k in last]
    return np.median(r, axis=0) if r else None


def check():
    F, last = paths("eval", FM4), last_values("eval")
    b = pd.read_pickle(C / "bank.pkl")
    g = b[(b.kind == "hidden-future") & b.day.isin(["20260918_1100", "20260919_1100"])].copy()
    ex = []
    for x in g.itertuples():
        f = change(F, last, x.day, int(x.now))
        ex.append(x.ref * f[int(x.h) - 1] if f is not None else np.nan)
    g["fm_hf"] = ex
    g = g.dropna(subset=["fm_hf", "gbm", "tabpfn_v2", "tabpfn_latest"])
    v10 = (g.gbm + g.tabpfn_v2 + g.tabpfn_latest) / 3
    R = lambda p: round(float(np.abs(p - g.y).sum() / g.refabs.sum()), 4)
    print("rows", len(g), "| reference 1.0 | fm_hf alone", R(g.fm_hf), "| v10 hf", R(v10),
          "| 0.5 v10 + 0.5 fm_hf", R(0.5 * v10 + 0.5 * g.fm_hf), "| 0.75/0.25", R(0.75 * v10 + 0.25 * g.fm_hf))


def hf_test(F, last):
    tr, te = pd.read_csv(ROOT / "data" / "raw" / "train.csv"), pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    trw = {r: g.pivot_table(index="minute_of_day", columns="unit", values="people") for r, g in tr.groupby("recording")}
    rel = te[te.id.isna()]
    out = []
    for r, h in te[te.kind == "hidden-future"].groupby("recording"):
        W = rel[rel.recording == r].pivot_table(index="minute_of_day", columns="unit", values="people")
        for tgt, hh in h.groupby("unit"):
            best = (np.inf, None, 1.0)  # host reference: best single visible camera, scaled on the training days
            for v in [c for c in W.columns if W[c].notna().mean() > 0.3]:
                ys, xs = [], []
                for w in trw.values():
                    if tgt in w.columns and v in w.columns:
                        ok = w[tgt].notna() & w[v].notna()
                        ys.append(w[tgt][ok].values); xs.append(w[v][ok].values)
                if not ys or sum(map(len, ys)) < 50:
                    continue
                y, xv = np.concatenate(ys), np.concatenate(xs)
                k = np.median(y) / max(np.median(xv), 1e-6)
                e = np.mean(np.abs(k * xv - y))
                if e < best[0]:
                    best = (e, v, k)
            _, rc, k = best
            for x in hh.itertuples():
                now = int(x.now_minute_of_day)
                s = W[rc].loc[now - 2:now].dropna()
                f = change(F, last, r, now)
                out.append((x.id, k * s.mean() * f[int(x.minute_of_day) - now - 1] if len(s) and f is not None else np.nan))
    return pd.DataFrame(out, columns=["id", "fm_hf"])


def build():
    base = yaml.safe_load(open(ROOT / "configs" / "v10.yaml"))
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    H = te[te.id.notna() & (te.kind == "forecast")]
    keys = [(x.recording, int(x.now_minute_of_day), x.unit, int(x.minute_of_day) - int(x.now_minute_of_day))
            for x in H.itertuples()]
    fm = {}
    for name, models in (("fm4", FM4), ("fm7", FM7)):
        F = paths("test", models)
        fm[name] = pd.DataFrame({"id": H.id.values, "chronos": [F[k[:3]][k[3] - 1] for k in keys]})
    hf = hf_test(paths("test", FM4), last_values("test"))
    print("hidden-future FM expert:", int(hf.fm_hf.notna().sum()), "/", len(hf), "holes")
    variants = {
        "v23a": ("v22fm with 7 forecasters averaged (+ Chronos-Bolt, Moirai-1.1 large, Moirai-MoE)", "fm7", None, None),
        "v23b": ("v22fm + hidden-future FM expert at 0.25 (hidden level at now x forecasters' plaza change; "
                 "validation says it hurts: 0.633 -> 0.645, a public probe only)", "fm4",
                 {"gbm": 0.25, "tabpfn_v2": 0.25, "tabpfn_latest": 0.25, "fm_hf": 0.25}, None),
        "v23c": ("v22fm with the FM forecast weight raised 0.5 -> 0.65 (gbm .05, TabPFN .30)", "fm4", None,
                 {"gbm": 0.05, "chronos": 0.65, "tabpfn_v2": 0.30}),
        "v23d": ("v22fm with the FM forecast weight lowered 0.5 -> 0.35 (gbm .15, TabPFN .50)", "fm4", None,
                 {"gbm": 0.15, "chronos": 0.35, "tabpfn_v2": 0.50}),
        "v23e": ("v23a + v23c: 7 forecasters averaged, FM forecast weight 0.65", "fm7", None,
                 {"gbm": 0.05, "chronos": 0.65, "tabpfn_v2": 0.30}),
    }
    for name, (msg, fmk, hfw, fcw) in variants.items():
        d = ROOT / "data" / "preds" / name
        d.mkdir(parents=True, exist_ok=True)
        for f in ("gbm.csv", "tabpfn.csv"):
            shutil.copy(ROOT / "data" / "preds" / "v10" / f, d / f)
        fm[fmk].to_csv(d / "chronos.csv", index=False)
        hf.to_csv(d / "fm_hf.csv", index=False)
        c = yaml.safe_load(yaml.safe_dump(base))
        c["name"] = name
        if hfw:
            c["blend"]["hidden_future"] = hfw
        if fcw:
            c["blend"]["forecast"] = fcw
        c["submit"] = {"message": f"{name}: {msg}"}
        (ROOT / "configs" / f"{name}.yaml").write_text(
            f"# {name}: {msg}. Inputs composed by scripts/build_fm_subs.py; do not rerun the chronos stage.\n"
            + yaml.safe_dump(c, sort_keys=False))
        r = subprocess.run([sys.executable, "run.py", "blend", "--config", f"configs/{name}.yaml"], cwd=ROOT,
                           capture_output=True, text=True)
        print(name, "|", [l for l in r.stdout.splitlines() if "check" in l or "fell back" in l], r.stderr[-300:] if r.returncode else "")


if __name__ == "__main__":
    {"check": check, "build": build}[sys.argv[1]]()
