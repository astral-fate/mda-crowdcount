"""TabPFN seed ensembles (random_state 0/1/2) and more estimators for HIDDEN holes, on both checks:
test-day folds (payload of exp_tabpfn_fc_hidIM, cameras A-M) and the replica runs r11@A/B.
  python experiments/exp_tab_seeds.py build    -> data/cache/seeds_{td,rep}_payload.pkl
  (modal runs, see main)                         python experiments/exp_tab_seeds.py eval"""
import pickle, subprocess, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
CACHE = ROOT / "data" / "cache"
VARIANTS = {"rs1": {"rs": 1}, "rs2": {"rs": 2}, "n32": {"n_estimators": 32}}


def build():
    td = {k: v for k, v in pickle.load(open(CACHE / "tabpfn_fcim_payload.pkl", "rb")).items() if k.startswith("him|")}
    rep = {}
    for tag in "AB":
        P = pickle.load(open(ROOT / "data" / "preds" / f"r11@{tag}" / "tabpfn_payload.pkl", "rb"))
        rep.update({f"{tag}|{k}": v for k, v in P.items() if k.startswith("hidden|")})
    for name, P in (("td", td), ("rep", rep)):
        out = {f"{k}|{vn}": dict(d, **opt) for k, d in P.items() for vn, opt in VARIANTS.items()}
        pickle.dump(out, open(CACHE / f"seeds_{name}_payload.pkl", "wb"))
        print(name, len(out), "cases")


def run():
    procs = []
    for name in ("td", "rep"):
        for v in ("v2", "latest"):
            cmd = [sys.executable, "-m", "modal", "run", "modal_app/tabpfn_hidden.py", "--payload", str(CACHE / f"seeds_{name}_payload.pkl"),
                   "--out", str(CACHE / f"seeds_{name}_{v}.pkl"), "--version", v]
            procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    for p in procs:
        _, e = p.communicate()
        if p.returncode:
            sys.exit(e.decode(errors="ignore")[-1500:])


def evaluate():
    import exp_tabpfn_fc_hidIM as FI
    import exp_tabpfn_more as EM
    from common import TRAIN_CAMS
    b = pd.read_pickle(CACHE / "bank.pkl")
    rows = []
    S = {v: pickle.load(open(CACHE / f"seeds_td_{v}.pkl", "rb")) for v in ("v2", "latest")}
    for key, vis, htr, hte in FI.him_cases():
        hold, hid, tgt = key
        if tgt not in ("cam_B", "cam_G", "cam_D"):
            continue
        d = pd.DataFrame({"day": hold, "cam": tgt, "tod": hte.index.values})
        for vn in VARIANTS:
            for v in ("v2", "latest"):
                d[f"{v}_{vn}"] = np.expm1(S[v][f"him|{key}|{vn}"])
        rows.append(d)
    R = {v: pickle.load(open(CACHE / f"seeds_rep_{v}.pkl", "rb")) for v in ("v2", "latest")}
    for tag in "AB":
        te = pd.read_csv(ROOT / "data" / "replica" / tag / "raw" / "test.csv")
        r = te.recording.iloc[0]
        H = te[te.id.notna()]
        for tgt in H[H.kind == "hidden"].unit.unique():
            hh = H[(H.kind == "hidden") & (H.unit == tgt)]
            d = pd.DataFrame({"day": r, "cam": tgt, "tod": hh.minute_of_day.values})
            for vn in VARIANTS:
                for v in ("v2", "latest"):
                    d[f"{v}_{vn}"] = np.expm1(R[v][f"{tag}|hidden|{r}|{tgt}|{vn}"])
            rows.append(d)
    X = pd.concat(rows)
    g = b[(b.kind == "hidden") & b.cam.isin(["cam_B", "cam_G", "cam_D"])].merge(X, on=["day", "cam", "tod"], how="inner")
    g = g.drop_duplicates(["day", "cam", "tod"])
    Rr = lambda p: round(float(np.abs(p - g.y).sum() / g.refabs.sum()), 4)
    per = lambda p: {d[4:8]: round(float(np.abs(p[m] - g.y[m]).sum() / g.refabs[m].sum()), 4) for d in sorted(g.day.unique()) for m in [g.day == d]}
    lat3 = (g.tabpfn_latest + g.latest_rs1 + g.latest_rs2) / 3
    v23 = (g.tabpfn_v2 + g.v2_rs1 + g.v2_rs2) / 3
    c = {"latest rs0": g.tabpfn_latest, "latest 3 seeds": lat3, "latest n32": g.latest_n32,
         "v13 blend": .8 * g.tabpfn_latest + .1 * g.tabpfn_v2 + .1 * g.gbm_mask,
         "v13 blend, 3 seeds": .8 * lat3 + .1 * v23 + .1 * g.gbm_mask,
         "v13 blend, n32": .8 * g.latest_n32 + .1 * g.v2_n32 + .1 * g.gbm_mask}
    print("rows", len(g))
    for n, p in c.items():
        print(f"{n:22s}", Rr(p), per(p))


if __name__ == "__main__":
    {"build": build, "run": run, "eval": evaluate}[sys.argv[1]]()
