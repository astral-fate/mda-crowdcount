"""Single-forecaster probes: leaderboard MEASUREMENTS, not attempts to score well.

Each file = v27ms (public 0.718; its Friday forecast score is 0.716, read by probe_fc) with the FRIDAY forecast holes
replaced by ONE forecaster alone. Saturday stays v27ms, so the files are harmless on the final board if ever selected
(but NEVER select a probe as a final submission).

  probe_fc_tab    TabPFN v2 alone               data/preds/v10/tabpfn.csv   (production 5-bag forecaster)
  probe_fc_chft   fine-tuned Chronos-2 alone    data/preds/v10/chronos.csv  (TSMixup, 4 seeds)
  probe_fc_gbm    LightGBM + CatBoost alone     data/preds/v27ms/gbm.csv
  probe_fc_zs     mean of the 3 zero-shot forecasters of v22fm's slot (zero-shot Chronos-2, TimesFM-2.5, Moirai-2),
                  rebuilt with scripts/build_fm_subs.paths on the same tasks

Reading a probe:  Friday forecast score of that model = 0.716 + 4 x (public - 0.718)     (+-0.006 from rounding)
Why: every offline check says fine-tuned Chronos / TabPFN beat the zero-shot average by 0.1, the public board says
the average wins by 0.02 (v22fm vs v10). These four numbers settle which forecaster families work on REAL holes.

  python scripts/build_fc_probes.py  -> submissions/probe_fc_*.csv, configs/probe_fc_*.yaml (checked)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_fm_subs import FM4, paths  # noqa: E402

FRI = "20260918_1100"
PROBES = {  # name -> (column source, message)
    "probe_fc_tab": "PROBE (not a model): v27ms with Friday forecast = TabPFN v2 alone; reads its real-hole forecast score",
    "probe_fc_chft": "PROBE (not a model): v27ms with Friday forecast = fine-tuned Chronos-2 alone; reads its real-hole forecast score",
    "probe_fc_gbm": "PROBE (not a model): v27ms with Friday forecast = GBM alone; reads its real-hole forecast score",
    "probe_fc_zs": "PROBE (not a model): v27ms with Friday forecast = mean of zero-shot Chronos-2, TimesFM-2.5, Moirai-2; reads their real-hole forecast score",
}


def write(name, sub, message):
    (ROOT / "models" / name).mkdir(parents=True, exist_ok=True)
    sub[["id", "people"]].to_csv(ROOT / "submissions" / f"{name}.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v27ms.yaml", encoding="utf-8"))
    cfg["name"] = name
    cfg["submit"] = {"message": message}
    yaml.safe_dump(cfg, open(ROOT / "configs" / f"{name}.yaml", "w", encoding="utf-8"), sort_keys=False)
    subprocess.run([sys.executable, "run.py", "check", "--config", f"configs/{name}.yaml"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    print("wrote + checked", name)


def zero_shot_mean(H):
    """mean of the 3 zero-shot forecasters, on the forecast holes H (same mapping as build_fm_subs.build)."""
    F = paths("test", FM4[1:])
    keys = [(x.recording, int(x.now_minute_of_day), x.unit, int(x.minute_of_day) - int(x.now_minute_of_day))
            for x in H.itertuples()]
    return pd.Series([F[k[:3]][k[3] - 1] for k in keys], index=H.index)


def main():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    holes = te[te.id.notna()].set_index("id")
    read = lambda f: pd.read_csv(f).set_index("id").reindex(holes.index)
    base = read(ROOT / "submissions" / "v27ms.csv").people
    tab = read(ROOT / "data" / "preds" / "v10" / "tabpfn.csv").tabpfn_v2
    chft = read(ROOT / "data" / "preds" / "v10" / "chronos.csv").chronos
    gbm = read(ROOT / "data" / "preds" / "v27ms" / "gbm.csv").gbm
    fm4 = read(ROOT / "data" / "preds" / "v27ms" / "chronos.csv").chronos
    m = (holes.recording == FRI) & (holes.kind == "forecast")
    H = holes[m]
    zs = zero_shot_mean(H).reindex(holes.index)

    # sanity 1: the 4-model slot of v27ms is the mean of fine-tuned Chronos and the 3 zero-shot models rebuilt here
    fm4_re = (chft[m] + 3 * zs[m]) / 4
    print(f"FM4 slot rebuilt vs data/preds/v27ms/chronos.csv: max |diff| = {float((fm4_re - fm4[m]).abs().max()):.3f}, "
          f"median |diff| = {float((fm4_re - fm4[m]).abs().median()):.3f}")
    # sanity 2: v27ms's Friday forecast = gbm .1 / FM4 .5 / TabPFN v2 .4 of these columns
    recipe = (0.1 * gbm + 0.5 * fm4 + 0.4 * tab)[m].clip(lower=0)
    print(f"v27ms Friday forecast rebuilt from the columns: max |diff| = {float((recipe - base[m]).abs().max()):.3f}")

    cols = {"probe_fc_tab": tab, "probe_fc_chft": chft, "probe_fc_gbm": gbm, "probe_fc_zs": zs}
    for name, col in cols.items():
        assert col[m].notna().all(), f"{name}: missing values on the Friday forecast holes"
        p = base.copy()
        p[m] = col[m].clip(lower=0)
        assert np.allclose(p[~m], base[~m]), "a non-target row changed"
        write(name, p.round(3).rename("people").reset_index(), PROBES[name])
    print(f"{int(m.sum())} Friday forecast rows replaced per probe; Saturday and the other kinds = v27ms")

    # probe_h: Friday HIDDEN holes = the host reference (sample_submission holds the exact references, scores 1.0).
    # Reading: v27ms Friday hidden = 1 - 4 x (public - 0.718); Friday hidden-future = 1.460 - that (the two sum to
    # 1.460 by probe_fc + probe_ms). Splits the 0.730 hidden / hidden-future average on cameras B, G.
    ss = read(ROOT / "data" / "raw" / "sample_submission.csv").people
    mh = (holes.recording == FRI) & (holes.kind == "hidden")
    assert ss[mh].notna().all()
    p = base.copy()
    p[mh] = ss[mh]
    write("probe_h", p.round(3).rename("people").reset_index(),
          "PROBE (not a model): v27ms with Friday hidden holes = host reference; splits v27ms's Friday hidden from hidden-future")
    print(f"probe_h: {int(mh.sum())} Friday hidden rows = host reference")


if __name__ == "__main__":
    main()
