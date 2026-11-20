"""G68 (2026-11-20): POOLED FINE-TUNING of TabPFN v2 for Saturday camera D hidden, on Modal (A100).
For each camera D rehearsal (B, C, F, Fri18) the model is fine-tuned on the POOLED table of that rehearsal: every
(other recording, camera) pair + the test day's own visible cameras, on the fixed template features (experiments/
exp_pooled_hidden.py; ~14-17k rows; camera D on the test day is never in it). The 4 Nov spike (D19/D20) fine-tuned per
case on ~2k rows and was unstable; this gives the fine-tune ~8x more rows and many cameras.
Members computed on Modal (modal_app/tabpfn_ft_pooled.py): pool_plain = plain TabPFN v2 on a random 10k pool context;
ft_pool = fine-tuned TabPFN v2 on the pool, predicting the D query rows.
PRE-REGISTERED (written before running):
  candidate  equal7 = equal mean of the six saved TabPFN generations (production members, seed 0) + ft_pool.
  Bar: equal7 beats the six-gen equal mean by > 0.01 on the 4-cell D mean AND in >= 3/4 D cells. Otherwise FAIL.
  Reported only: ft_pool alone, pool_plain alone (does fine-tuning help at all), equal7 with pool_plain.
  python experiments/exp_ft_pooled_D.py prep      # writes data/cache/ft_pooled_D_payload.pkl
  (Modal) python -m modal run modal_app/tabpfn_ft_pooled.py
  python experiments/exp_ft_pooled_D.py score     # reads data/cache/ft_pooled_D_pred.pkl
"""
import pickle, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / p))
GENS = ["v2", "v2.5", "v2.6", "v3", "v3.5", "auto"]
PAY = ROOT / "data" / "cache" / "ft_pooled_D_payload.pkl"
PRED = ROOT / "data" / "cache" / "ft_pooled_D_pred.pkl"


def prep():
    import exp_pooled_hidden as EP
    from common import ALL_CAMS
    from exp_hidden_residual_transfer import MODES
    tgts, reh = MODES["D"]
    EP.TGTS, EP.REH = tgts, reh
    feats = EP.TEMPLATE + ["tgt_id"] + [f"is_{c}" for c in ALL_CAMS]
    out = {}
    for name in reh:
        _, pool, query, b, _ = EP.build(name)
        tgt = tgts[0]
        assert tgt == "cam_D" and len(tgts) == 1
        assert not ((pool.src == "testday") & (pool.tgt_id == ALL_CAMS.index(tgt))).any(), "test-day D leaked into pool"
        bt = b[b.cam == tgt].set_index("tod")
        q = query[tgt].reindex(bt.index)
        out[name] = dict(X=pool[feats].values.astype("float32"), y=np.log1p(pool.y.values).astype("float32"),
                         Xq=q[feats].values.astype("float32"), tod=bt.index.values, ytrue=bt.y.values, ref=bt.ref.values)
        print(name, out[name]["X"].shape, out[name]["Xq"].shape, flush=True)
    PAY.write_bytes(pickle.dumps(out))
    print("wrote", PAY, f"{PAY.stat().st_size / 2**20:.1f} MB")


def score():
    saved = pd.read_pickle(ROOT / "logs" / "tabpfn_gen_D_preds.pkl")
    P, pay = pickle.loads(PRED.read_bytes()), pickle.loads(PAY.read_bytes())
    rows = []
    for name, d in pay.items():
        sv = saved[(saved.rehearsal == name) & (saved.cam == "cam_D")].set_index("tod").reindex(d["tod"])
        assert np.allclose(sv.y.values, d["ytrue"])
        den = np.abs(d["ref"] - d["ytrue"]).sum()
        sc = lambda p: float(np.abs(p - d["ytrue"]).sum() / den)
        six = sv[GENS].values
        r = dict(rehearsal=name, equal6=sc(six.mean(1)))
        for k in ("ft_pool", "pool_plain"):
            if k in P[name]:
                p = np.clip(np.expm1(P[name][k]), 0, None)
                r[k] = sc(p)
                r[f"equal7_{k}"] = sc(np.c_[six, p].mean(1))
        r["ft_info"] = P[name].get("info", "")
        rows.append(r)
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    print(R.drop(columns=["rehearsal", "ft_info"]).mean().round(4).to_string())
    d, w = R.equal7_ft_pool.mean() - R.equal6.mean(), int((R.equal7_ft_pool < R.equal6).sum())
    print(f"VERDICT G68 equal7(ft_pool) vs six-gen equal {d:+.4f}, better in {w}/4 D cells -> "
          + ("PASS" if d < -0.01 and w >= 3 else "FAIL") + " (bar: < -0.01 and >= 3/4)")
    R.to_csv(ROOT / "logs" / "ft_pooled_D.csv", index=False)


if __name__ == "__main__":
    {"prep": prep, "score": score}[sys.argv[1]]()
