"""Post-hoc robustness checks for the external comparisons. Keep the six primary tests separate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from e5_supplement import (ROOT, SEED, REPS, METRICS, EXTERNAL, read, sha, save, require,
                           write_csv, external, load_split, metrics, inference)

HISTORY = ROOT / 'configs/experiments/selections/crossproject_500_seed20261111.json'


def outside_old(rows):
    old = read(HISTORY)
    records = old['samples']
    raw = json.dumps(records, sort_keys=True, ensure_ascii=False).encode()
    index = {r['dataset_row']: r for r in records}
    require(len(index) == len(records) == 500 and hashlib.sha256(raw).hexdigest() == old['selection_sha256'],
            'Changed old 500')
    remaining = []
    for r in rows:
        earlier = index.get(r['dataset_row'])
        remaining.append(earlier is None)
        if earlier:
            require(all(r[k] == earlier[k] for k in ('repository', 'issue_id', 'before_fix_sha', 'query_sha256'))
                    and hashlib.sha256(json.dumps(r['gold'], sort_keys=True).encode()).hexdigest()
                    == earlier['labels_sha256'], 'SWE overlap mismatch')
    require(sum(remaining) == 1008, 'Historical overlap changed')
    return np.array(remaining)


def comparisons(values, repos, selections, metrics_to_test):
    results = []
    for subset, mask in selections.items():
        selected = np.array(repos)[mask].tolist()
        for method in EXTERNAL:
            for metric in metrics_to_test:
                j = METRICS.index(metric)
                e5, baseline = values['E5'][mask, j], values[method][mask, j]
                t = inference(e5-baseline, selected, seed=SEED, repetitions=REPS)
                lo, hi = t['ci95_project_stratified_bootstrap']
                results.append(dict(subset=subset, n=len(selected), metric=metric, method=method,
                                    E5=e5.mean(), baseline=baseline.mean(), delta=t['delta'], low=lo, high=hi,
                                    p=t['p_two_sided_paired_randomization'], wins=t['wins'],
                                    ties=t['ties'], losses=t['losses']))
    prior = 0.
    for i, r in enumerate(sorted(results, key=lambda x: x['p'])):
        prior = max(prior, min(1., (len(results)-i)*r['p']))
        r['holm'] = prior
    return results


def run(folder):
    rows, cases, _, summary = load_split('test')
    sources = {}
    values, failed = external(rows, sources)
    require(all(read(ROOT/'docs/e5-supplement/p0/protocol.json')['sources'][k] == v
                for k, v in sources.items()), 'Changed external inputs')
    values['E5'] = np.array([metrics(r, o) for r, (_, o) in zip(rows, cases, strict=True)])
    failed['E5'] = [np.array([r['status'] == 'failed' for r in rows])]
    repos = [r['repository'] for r in rows]
    remaining = outside_old(rows)
    success = ~np.any([f for flags in failed.values() for f in flags], axis=0)
    folder.mkdir(exist_ok=False, parents=True)
    write_csv(folder/'membership.csv', [dict(position=r['position'], outside_old500=int(a), all_success=int(b))
                                        for r, a, b in zip(rows, remaining, success, strict=True)])
    write_csv(folder/'sensitivity.csv', comparisons(values, repos, {'outside_old500': remaining,
              'all_success': success}, ['MAP@10']))
    write_csv(folder/'all-metrics.csv', comparisons(values, repos, {'test': np.ones(len(rows), bool)}, METRICS))
    save(folder/'audit.json', dict(history=sha(HISTORY), inputs=sources, identity=summary['identity'],
                                   seed=SEED, repetitions=REPS, families={'sensitivity': 12, 'all-metrics': 36}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
