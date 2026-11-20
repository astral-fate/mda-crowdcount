"""Compare model families / blends on cached CV folds."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor
import train as T
from cv_lab import evaluate, get_folds
from features import FC_FEATS, MS_FEATS, hidden_feats, hidden_future_feats

folds = get_folds()
ROUNDS = dict(fc=600, hid=500, hf=500, ms=400)


def lgbm(X, y, Xt, rounds, seeds=(0,)):
    ps = []
    for s in seeds:
        p = dict(T.PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s)
        ps.append(lgb.train(p, lgb.Dataset(X, y), rounds).predict(Xt))
    return np.mean(ps, 0)


def cat(X, y, Xt, rounds):
    m = CatBoostRegressor(loss_function="MAE", iterations=rounds * 2, learning_rate=0.05, depth=6,
                          verbose=0, random_seed=0, thread_count=-1)
    m.fit(X, y)
    return m.predict(Xt)


def make(model):
    def fc(tr, te):
        return np.expm1(te.lref + model(tr[FC_FEATS], np.log1p(tr.y) - tr.lref, te[FC_FEATS], ROUNDS["fc"]))
    def hid(tr, te, vis):
        f = hidden_feats(vis); return np.expm1(model(tr[f], np.log1p(tr.y), te[f], ROUNDS["hid"]))
    def hf(tr, te, d):
        f = hidden_future_feats(d["vis"]); return np.expm1(model(tr[f], np.log1p(tr.y), te[f], ROUNDS["hf"]))
    def ms(tr, te):
        return np.expm1(te.lref + model(tr[MS_FEATS], np.log1p(tr.y) - tr.lref, te[MS_FEATS], ROUNDS["ms"]))
    return fc, hid, hf, ms


def blend(models, w):
    def m(X, y, Xt, r):
        return sum(wi * mi(X, y, Xt, r) for wi, mi in zip(w, models))
    return m


if __name__ == "__main__":
    variants = {
        "lgbm": lambda X, y, Xt, r: lgbm(X, y, Xt, r),
        "lgbm3seed": lambda X, y, Xt, r: lgbm(X, y, Xt, r, seeds=(0, 1, 2)),
        "cat": cat,
    }
    variants["lgbm+cat"] = blend([variants["lgbm3seed"], cat], [0.5, 0.5])
    for name, m in variants.items():
        print(name, end=": ")
        evaluate(folds, *make(m))
