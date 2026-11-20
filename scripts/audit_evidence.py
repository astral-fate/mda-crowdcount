"""Read-only audit of saved evidence; writes only docs/audit_20261107/ outputs."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'audit_20261107'
sys.path.insert(0, str(ROOT / 'scripts'))


def main():
    OUT.mkdir(exist_ok=True)
    inventory, summaries = [], []
    for folder in ['docs', 'logs', 'experiments', 'scripts', 'src', 'configs', 'tests', 'modal_app', 'progress', 'submissions']:
        for p in sorted((ROOT / folder).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or OUT in p.parents:
                continue
            raw = p.read_bytes()
            inventory.append(dict(path=p.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
            if p.suffix in ['.log', '.py', '.md', '.txt']:
                lines = raw.decode('utf-8', errors='replace').splitlines()
                failures = [f'{i+1}: {s[:240]}' for i, s in enumerate(lines)
                            if any(x in s for x in ['Traceback (most recent', 'OutOfMemoryError', 'CUDA out of memory', 'AssertionError'])]
                summaries.append(dict(path=p.relative_to(ROOT).as_posix(), lines=len(lines), failure_markers=failures,
                                      tail=lines[-12:] if p.suffix == '.log' else []))
    pd.DataFrame(inventory).to_csv(OUT / 'file_inventory.csv', index=False)
    (OUT / 'text_scan.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    te = pd.read_csv(ROOT / 'data/raw/test.csv')
    holes = te[te.id.notna()].set_index('id')
    ss = pd.read_csv(ROOT / 'data/raw/sample_submission.csv').set_index('id').people
    subs, checks = {}, []
    for p in sorted((ROOT / 'submissions').glob('*.csv')):
        d = pd.read_csv(p)
        ok = list(d.columns) == ['id', 'people'] and d.id.is_unique and set(d.id) == set(ss.index)
        ok = ok and bool(np.isfinite(d.people).all() and (d.people >= 0).all())
        checks.append(dict(name=p.stem, rows=len(d), valid=ok))
        if ok:
            subs[p.stem] = d.set_index('id').people.reindex(holes.index)
    pd.DataFrame(checks).to_csv(OUT / 'submission_checks.csv', index=False)
    pairs = [('v27ms','v36shr'), ('v36shr','v37sat'), ('v36shr','v38gpool'), ('v27ms','v35lk'),
             ('v27ms','probe_fc_tab'), ('v27ms','probe_fc_chft'), ('v27ms','probe_fc_gbm'), ('v27ms','probe_fc_zs')]
    changes = []
    for a, b in pairs:
        delta = (subs[b] - subs[a]).abs()
        for (day, kind, cam), g in holes.assign(delta=delta).groupby(['recording','kind','unit']):
            n = int((g.delta > 1e-8).sum())
            if n:
                changes.append(dict(parent=a, child=b, day=day, kind=kind, camera=cam, changed=n, mean_abs_delta=g.delta.mean()))
    pd.DataFrame(changes).to_csv(OUT / 'submission_deltas.csv', index=False)
    import backtest_validation as V
    bank = pd.read_pickle(ROOT / 'data/cache/bank_v2.pkl')
    coverage = []
    for (copy, kind), g in bank.groupby(['copy','kind']):
        for name in ['gbm','tabpfn_v2','tabpfn_latest','chronos','chronos_zs','timesfm','moirai','chronos_ms_ft','ref','y']:
            coverage.append(dict(copy=copy, kind=kind, column=name, rows=len(g), finite=int(np.isfinite(g[name]).sum())))
    pd.DataFrame(coverage).to_csv(OUT / 'bank_coverage.csv', index=False)
    scores = V.evaluate(bank)
    scores.to_csv(OUT / 'recipe_scores.csv')
    # Demonstrate scorer behavior when a prediction is absent without altering saved data.
    toy = pd.DataFrame({'copy':['demo','demo'], 'kind':['forecast','forecast'], 'y':[0.,0.], 'ref':[1.,1.]})
    scorer_demo = dict(complete=float(V.copy_scores(toy,np.array([1.,1.])).iloc[0]),
                       one_missing=float(V.copy_scores(toy,np.array([1.,np.nan])).iloc[0]),
                       all_missing=float(V.copy_scores(toy,np.array([np.nan,np.nan])).iloc[0]))
    summary = dict(files=len(inventory), text_files=len(summaries), submissions=len(checks),
                   invalid_submissions=[x['name'] for x in checks if not x['valid']], bank_rows=len(bank),
                   source_map=V.src_map(bank), scorer_missing_prediction_demo=scorer_demo,
                   missing_v27ms_predictions=int((~np.isfinite(V.predict(bank,V.RECIPES['v27ms']))).sum()),
                   error_logs=[x['path'] for x in summaries if x['failure_markers'] and x['path'].startswith('logs/')])
    (OUT / 'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
