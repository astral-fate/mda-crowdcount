def test_rep_placeholder_resolves(monkeypatch):
    monkeypatch.setenv("MDA_REP", "C")
    import pipeline as P
    pred, extra = P.chronos_paths({"pred": "data/replica/chronos_{rep}_s0.pkl",
                                   "extra_preds": ["data/replica/chronos_{rep}_s1.pkl"]})
    assert pred.name == "chronos_C_s0.pkl" and [p.name for p in extra] == ["chronos_C_s1.pkl"]


def test_plain_paths_unchanged(monkeypatch):
    monkeypatch.delenv("MDA_REP", raising=False)
    import pipeline as P
    pred, extra = P.chronos_paths({"pred": "data/cache/chronos_ft_pred_mixup.pkl"})
    assert pred.name == "chronos_ft_pred_mixup.pkl" and extra == []
