"""v30cf = v27ms + 0.3 x the "blind" change model (src/change_model.py) on FRIDAY hidden-future holes only (B, G).

Friday only: the public board is very likely Friday (52.4% of holes = "approximately 52%") and the final board Saturday;
the model helps B/G (crowd-flow links lead into them) but was slightly worse for D (Saturday's hidden camera) offline.

  python scripts/build_v30cf.py validate   -> reproduces the offline check with this code (test-day folds;
                                               spike: hidden-future 0.5591 -> 0.5231 at 0.3)
  python scripts/build_v30cf.py build      -> data/preds/v30cf/ (v27ms preds + change_hf.csv), configs/v30cf.yaml,
                                               submissions/v30cf.csv (via run.py blend), with output checks
Each test day's model is trained on every OTHER recording's released rows (as validated); inputs use rows <= now only.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import change_model as C  # noqa: E402

TEST = ["20260918_1100", "20260919_1100"]
HIDDEN = {"20260918_1100": ["cam_B", "cam_G"], "20260919_1100": ["cam_D"]}
W_CHANGE = 0.3
APPLY_DAYS = ["20260918_1100"]  # Friday only; Saturday keeps v27ms


def models(Ws, rec):
    full = {r: C.frame(W, r, rec) for r, W in Ws.items()}
    return {d: C.fit_blind([full[r] for r in Ws if r != d]) for d in TEST}


def validate():
    import backtest_validation as V
    Ws, rec = C.load_released()
    M = models(Ws, rec)
    b = pd.read_pickle(ROOT / "data" / "cache" / "bank_v2.pkl")
    b = b[b["copy"].isin(TEST)].reset_index(drop=True)
    b["ours"] = V.predict(b, V.RECIPES["v27ms"])
    H, hid_rows = b[b.kind == "hidden-future"].copy(), b[b.kind == "hidden"]
    for d in TEST:
        for hid, g in H[H.day == d].groupby("hid"):
            hidden = re.findall(r"cam_[A-M]", str(hid))
            f = C.frame(Ws[d], d, rec, hidden=hidden).set_index(["now", "cam"])
            X = f.reindex(list(zip(g.now.astype(int), g.cam)))
            hr = hid_rows[(hid_rows.day == d) & (hid_rows.hid == hid)].set_index(["cam", "tod"]).ours
            base = np.array([hr.get((c, int(n)), np.nan) for c, n in zip(g.cam, g.now)])
            H.loc[g.index, "change"] = C.ramp(base, M[d].predict(X[C.CTX]), g.h.values)
    H = H[H[["change", "ours"]].notna().all(axis=1)]
    H["v30cf"] = (1 - W_CHANGE) * H.ours + W_CHANGE * H.change
    sc = lambda g, c: np.abs(g[c] - g.y).sum() / np.abs(g.ref - g.y).sum()
    print(f"hidden-future, real test-day folds ({len(H)} rows): v27ms {sc(H, 'ours'):.4f} -> v30cf {sc(H, 'v30cf'):.4f}")
    print(H.groupby("day").apply(lambda g: pd.Series({c: sc(g, c) for c in ("ours", "v30cf")}), include_groups=False).round(4))


def build():
    Ws, rec = C.load_released()
    M = models(Ws, rec)
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    base_sub = pd.read_csv(ROOT / "submissions" / "v27ms.csv").set_index("id").people
    hid = te[te.kind == "hidden"].assign(p=lambda x: x.id.map(base_sub)).set_index(["recording", "unit", "minute_of_day"]).p
    rows = []
    for d in APPLY_DAYS:
        f = C.frame(Ws[d], d, rec, hidden=HIDDEN[d]).set_index(["now", "cam"])
        H = te[(te.recording == d) & (te.kind == "hidden-future")]
        X = f.reindex(list(zip(H.now_minute_of_day.astype(int), H.unit)))
        base = []
        for c, n in zip(H.unit, H.now_minute_of_day.astype(int)):  # our hidden prediction at now (or the latest before)
            v = np.nan
            for k in range(0, 6):
                v = hid.get((d, c, n - k), np.nan)
                if np.isfinite(v):
                    break
            base.append(v)
        base = np.array(base)
        assert np.isfinite(base).all(), f"{d}: no hidden prediction at now for {int((~np.isfinite(base)).sum())} holes"
        ch = M[d].predict(X[C.CTX])
        rows.append(pd.DataFrame({"id": H.id.values, "change_hf": C.ramp(base, ch, H.horizon.values)}))
        print(d, "hidden-future holes", len(H), "cameras", sorted(H.unit.unique()), "mean change", round(float(ch.mean()), 4))
    chg = pd.concat(rows, ignore_index=True)
    pdir = ROOT / "data" / "preds" / "v30cf"
    if pdir.exists():
        shutil.rmtree(pdir)
    shutil.copytree(ROOT / "data" / "preds" / "v27ms", pdir)
    chg.to_csv(pdir / "change_hf.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "v27ms.yaml", encoding="utf-8"))
    cfg["name"] = "v30cf"
    cfg["blend"]["hidden_future"] = {"gbm": 0.7 * 0.334, "tabpfn_v2": 0.7 * 0.333, "tabpfn_latest": 0.7 * 0.333,
                                     "change_hf": W_CHANGE}
    cfg["submit"] = {"message": "v30cf: v27ms + 0.3 change model on FRIDAY hidden-future (B, G): other cameras' movement + "
                                "prayer clock predict the hidden camera's next-15-min change; offline hf 0.559 -> 0.523"}
    yaml.safe_dump(cfg, open(ROOT / "configs" / "v30cf.yaml", "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
    subprocess.run([sys.executable, "run.py", "blend", "--config", "configs/v30cf.yaml"], cwd=ROOT, check=True)
    # output checks: only hidden-future rows change, and exactly as 0.7 x v27ms + 0.3 x change
    new = pd.read_csv(ROOT / "submissions" / "v30cf.csv").set_index("id").people
    kind = te[te.id.notna()].set_index("id").kind.reindex(new.index)
    other = kind != "hidden-future"
    assert np.allclose(new[other], base_sub.reindex(new.index)[other], atol=1e-3), "non-hidden-future rows changed"
    hf = chg.set_index("id").change_hf
    expect = (1 - W_CHANGE) * base_sub.reindex(hf.index) + W_CHANGE * hf
    assert np.allclose(new.reindex(hf.index), expect.clip(lower=0), atol=2e-3), "hidden-future rows are not the 0.7/0.3 blend"
    rel = (new.reindex(hf.index) - base_sub.reindex(hf.index)).abs().mean() / base_sub.reindex(hf.index).mean()
    print(f"checks passed: only {len(hf)} hidden-future rows differ from v27ms (mean change {rel:.1%})")


if __name__ == "__main__":
    {"validate": validate, "build": build}[sys.argv[1]]()
