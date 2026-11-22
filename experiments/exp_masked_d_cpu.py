"""Pooled camera-withholding rehearsal, with optional extra weight on D."""
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import exp_pooled_hidden as pool
from exp_d_specialist import REH

pool.TGTS = ["cam_D"]
pool.REH = REH
scores = []
for fold in REH:
    _, train, queries, truth, _ = pool.build(fold)
    if fold == "Fri18":
        truth = truth[truth.hid.astype(str).str.contains("cam_D")]
    features = pool.TEMPLATE + ["tgt_id"]
    test = queries["cam_D"].reindex(truth.tod)
    for weight in [1, 3]:
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, max_leaf_nodes=15, random_state=42)
        model.fit(train[features], train.y, sample_weight=np.where(train.is_cam_D, weight, 1))
        pred = model.predict(test[features])
        score = np.abs(pred-truth.y).sum()/np.abs(truth.ref-truth.y).sum()
        scores.append((fold,weight,score,len(truth)))
result = pd.DataFrame(scores, columns=["fold","D_weight","score","rows"])
print(result)
result.to_csv(pool.ROOT/"logs/masked_d_cpu.csv",index=False)
