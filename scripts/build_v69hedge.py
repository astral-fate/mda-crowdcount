"""v69hedge = FINAL PICK 2 candidate (replaces v68hedge), 2026-11-20/21.
= v68hedge with ONLY the 285 Saturday camera D hidden rows replaced by the G76 combo recipe:
  equal mean of 7 members = the six production TabPFN generations (v2, 2.5, 2.6, 3, 3.5, auto) refit on the
  production table (Rawdah slot-phase features) PLUS the G66 neighbour-estimate columns (ne_c5, ne_x), and
  the G68 pooled fine-tuned TabPFN v2 (all recordings x all cameras, test-day camera D never in the pool).
G76 on rehearsals: 0.5777 vs production 0.5831 (-0.0054, better in 3/4 D cells). Below the -0.01 bar, so it is only
a HEDGE pick (Kaggle keeps the better of the two finals); pick 1 stays v67s10final.
Friday rows identical to v67/v68 -> public score must read 0.621.
Saturday forecast = v68hedge (v28_23d recipe) with TabPFN-TS-3 (tfu, own history) added as a 4th zero-shot member
(G77: 0.5706 vs 0.5751 on that recipe, 7/8 folds, Sat19 fold better; hedge rule only). Applied as a delta:
row += 0.2625 * (mean4 - mean3) = 0.2625 * (tfu - mean(Chronos-2 zs, TimesFM-2.5, Moirai-2)) / 4.
GPU on Modal (credits): apps mda-tabpfn-gens-ne (A10G) and mda-tabpfn-ft-pooled (A100), run in parallel.
  python scripts/build_v69hedge.py prep | run | build
Control: the six generations WITHOUT ne (slot only) are refit too and must reproduce the production rows
(data/cache/v56_satD_slot_generations.csv equal_all) within mean |diff| < 0.5 people."""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
SAT, KEY = "20260919_1100", "hidden|20260919_1100|cam_D"
PAY = ROOT / "data" / "cache" / "v69_payload.pkl"
PRED = ROOT / "data" / "cache" / "v69_pred.pkl"
OUT = ROOT / "data" / "cache" / "v69_satD_members.csv"
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]


def holes():
    te = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    return te[te.id.notna()]


def prep():
    from common import ALL_CAMS
    from features import hidden_feats
    from build_v56slot import with_slot
    from exp_neighbour_feat import neighbour
    import exp_pooled_hidden as EP
    h = holes()
    sel = h[(h.recording == SAT) & (h.kind == "hidden") & (h.unit == "cam_D")]
    d = pickle.load(open(ROOT / "data" / "preds" / "v10" / "tabpfn_payload.pkl", "rb"))[KEY]
    vis = [c for c in ALL_CAMS if c != "cam_D"]
    feats = hidden_feats(vis)
    assert d["Xte"].shape[1] == len(feats) and feats.index("tod") == 120
    assert np.allclose(d["Xte"][:, 120], sel.minute_of_day.values), "payload rows not in hole order"
    trn = pd.DataFrame(d["Xtr"], columns=feats).assign(y=np.expm1(d["ytr"].astype(float)))
    tst = pd.DataFrame(d["Xte"], columns=feats)
    top = neighbour(trn, tst, vis)
    print("neighbour cameras (top 3 by weight):", top, "| ne_c5 NaN in test:", int(tst.ne_c5.isna().sum()))
    Xtr_s, Xte_s = with_slot(d["Xtr"], 120), with_slot(d["Xte"], 120)
    ne_tr, ne_te = trn[["ne_c5", "ne_x"]].values.astype("float32"), tst[["ne_c5", "ne_x"]].values.astype("float32")
    gens = {"slot": dict(Xtr=Xtr_s, ytr=d["ytr"], Xte=Xte_s),                       # control = production recipe
            "slot_ne": dict(Xtr=np.hstack([Xtr_s, ne_tr]), ytr=d["ytr"], Xte=np.hstack([Xte_s, ne_te]))}
    # G68 pooled table for the REAL Saturday: every (other recording, camera) pair + Saturday's visible cameras
    EP.TGTS, EP.REH = ["cam_D"], {"Sat": (ROOT / "data" / "raw", SAT, SAT)}
    _, pool, query, _, _ = EP.build("Sat")
    assert not ((pool.src == "testday") & (pool.tgt_id == ALL_CAMS.index("cam_D"))).any(), "Saturday D in the pool"
    ff = EP.TEMPLATE + ["tgt_id"] + [f"is_{c}" for c in ALL_CAMS]
    q = query["cam_D"].reindex(sel.minute_of_day.values)
    assert q[ff].notna().any(axis=1).all()
    ft = dict(X=pool[ff].values.astype("float32"), y=np.log1p(pool.y.values).astype("float32"),
              Xq=q[ff].values.astype("float32"))
    print("gens", {k: v["Xtr"].shape for k, v in gens.items()}, "| pool", ft["X"].shape, "query", ft["Xq"].shape)
    PAY.write_bytes(pickle.dumps(dict(ids=sel.id.values, gens=gens, ft=ft)))
    print("wrote", PAY)


def run():
    import modal
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    tokens = {k: os.environ.get(k, "") for k in ("HF_TOKEN", "TABPFN_TOKEN")}
    pay = pickle.loads(PAY.read_bytes())
    fg = modal.Function.from_name("mda-tabpfn-gens-ne", "one")
    ff = modal.Function.from_name("mda-tabpfn-ft-pooled", "one")
    call_ft = ff.spawn("v69_Sat", pickle.dumps(pay["ft"]), tokens)          # A100, the slow one
    names = list(pay["gens"])
    res = {n: pickle.loads(r) for n, r in zip(names, fg.starmap(
        [(n, pickle.dumps(pay["gens"][n]), tokens) for n in names]))}
    print("generations done", list(res), flush=True)
    res["ft"] = pickle.loads(call_ft.get())
    print("fine-tune done", res["ft"].get("info"))
    PRED.write_bytes(pickle.dumps(res))
    print("wrote", PRED)


def build():
    from build_v60 import SUB, write
    pay, P = pickle.loads(PAY.read_bytes()), pickle.loads(PRED.read_bytes())
    ids = pay["ids"]
    ex = lambda a: np.clip(np.expm1(np.asarray(a, float)), 0, None)  # noqa: E731
    ctrl = np.c_[[ex(P["slot"][g]) for g in GENS]].T.mean(1)
    ne6 = np.c_[[ex(P["slot_ne"][g]) for g in GENS]].T
    ftp = ex(P["ft"]["ft_pool"])
    cand = np.c_[ne6, ftp].mean(1)
    prod = pd.read_csv(ROOT / "data" / "cache" / "v56_satD_slot_generations.csv", index_col=0).reindex(ids).equal_all
    dc = np.abs(ctrl - prod.values)
    print(f"control (slot, no ne) vs production rows: mean |diff| {dc.mean():.3f}, max {dc.max():.3f}")
    assert dc.mean() < 0.5, "control does not reproduce production -> pipeline mismatch, do not submit"
    M = pd.DataFrame({**{f"ne_{g}": ne6[:, i] for i, g in enumerate(GENS)}, "ft_pool": ftp, "control6": ctrl,
                      "prod": prod.values, "v69": cand}, index=pd.Index(ids, name="id"))
    M.to_csv(OUT)
    r = cand / np.maximum(prod.values, 1e-6)
    print(f"v69 vs production on Saturday D: sum {cand.sum():.0f} vs {prod.sum():.0f}; mean |diff| "
          f"{np.abs(cand - prod.values).mean():.2f}; ratio p5/p50/p95 {np.percentile(r, [5, 50, 95]).round(3)}")
    h = holes().set_index("id")
    rd = lambda n: pd.read_csv(SUB / f"{n}.csv").set_index("id").people.reindex(h.index)  # noqa: E731
    a, base = rd("v67s10final"), rd("v68hedge")
    m = (h.recording == SAT) & (h.kind == "hidden") & (h.unit == "cam_D")
    assert m.sum() == len(ids) == 285 and set(h.index[m]) == set(ids)
    assert ((base[m] - prod.reindex(h.index[m]).values).abs() < 1e-3).all(), "v68 Saturday D rows are not production"
    p = base.copy()
    p[ids] = cand
    # forecast: TabPFN-TS-3 as 4th zero-shot member (G77)
    from build_fm_subs import C, CH, paths
    Z3 = paths("test", [("zs", CH, "zero")]), paths("test", [("t", [C / "fm_timesfm.pkl"], "zero")]),         paths("test", [("m", [C / "fm_moirai.pkl"], "zero")])
    TF = paths("test", [("tfu", [C / "fm_tfu.pkl"], "zero")])
    mf = (h.recording == SAT) & (h.kind == "forecast")
    dl = []
    for x in h[mf].itertuples():
        k, j = (x.recording, int(x.now_minute_of_day), x.unit), int(x.minute_of_day) - int(x.now_minute_of_day) - 1
        dl.append(0.2625 * (TF[k][j] - np.mean([z[k][j] for z in Z3])) / 4)
    dl = np.asarray(dl)
    assert np.isfinite(dl).all()
    p[mf] = (base[mf] + dl).clip(lower=0)
    print(f"Saturday forecast rows {int(mf.sum())}: mean |delta| {np.abs(dl).mean():.3f} people, "
          f"relative p5/p95 {np.percentile(p[mf] / base[mf].clip(lower=1e-6), [5, 95]).round(3)}")
    m2 = m | mf
    assert ((p[~m2] - base[~m2]).abs() < 1e-9).all(), "rows outside Saturday cam_D hidden / Saturday forecast changed"
    fri = h.recording != SAT
    assert ((p[fri] - a[fri]).abs() < 1e-9).all(), "Friday rows must equal v67s10final (public 0.621)"
    write("v69hedge", p, "v68hedge", "v69hedge: v68hedge + Sat cam_D hidden = G76 combo; Sat forecast + TabPFN-TS-3 4th zero-shot (G77)",
          h, base, "v68hedge", built_by="scripts/build_v69hedge.py")


if __name__ == "__main__":
    {"prep": prep, "run": run, "build": build}[sys.argv[1]]()
