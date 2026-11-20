"""Zero-shot foundation-model tasks for every replica copy (validation bank v2), in the fm_tasks.pkl format that
scripts/fm_forecast.py reads: {tag: [(("eval", tag, now, cam), history list), ...]}. The history is exactly what the
fine-tuned Chronos sees (src/chronos_tasks.task: the copy's released rows up to and including `now`, 360 min).

  python scripts/replica_fm_tasks.py            -> data/cache/fm_tasks_replica.pkl (all layouts)
  then e.g.  .venv_fm/Scripts/python scripts/fm_forecast.py timesfm fm_tasks_replica.pkl fm_timesfm_replica.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))


def export(tags):
    from chronos_ft_tasks import split_tasks
    from chronos_tasks import task
    from replica_v2_models import released
    out = {}
    for t in tags:
        R, W, te, rec = released(t)
        tasks = []
        for now in sorted(te[te.kind == "forecast"].now_minute_of_day.unique()):
            Wn = W.copy()
            Wn.loc[Wn.index > now, :] = np.nan
            tasks.append(task(Wn, R, int(now), rec))
        out[t] = [(("eval", t, int(x["key"][1]), x["key"][2]), [float(v) for v in x["target"]]) for x in split_tasks(tasks)]
    return out


if __name__ == "__main__":
    from replica_layouts import LAYOUTS
    P = export([l.tag for l in LAYOUTS])
    pickle.dump(P, open(ROOT / "data" / "cache" / "fm_tasks_replica.pkl", "wb"), protocol=4)
    print({t: len(v) for t, v in P.items()})
