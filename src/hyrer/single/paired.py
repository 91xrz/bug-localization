"""Deterministic paired AP tests. Keep raw tests distinct from family adjustments."""
from pathlib import Path

import numpy as np

from hyrer.config import ROOT, load_config, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation import statistics
from hyrer.retrieval.embeddings import digest
from .common import WORK, check, save, sha

PLAN = load_config(ROOT/'configs/blranker-analysis.yaml')
FAMILIES = PLAN['families']
OPTIONS = {k: PLAN[k] for k in ('seed', 'repetitions')}
VERSION = sha256_file(Path(statistics.__file__))


def holm(rows, family):
    """Apply monotone step down within exactly the pre-declared family."""
    check(rows and len({(r['left'], r['right'], r['scope']) for r in rows}) == len(rows), family)
    previous = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r['p_raw'])):
        check(0 <= row['p_raw'] <= 1, family)
        previous = min(1., max(previous, (len(rows)-i) * row['p_raw']))
        row.update(family=family, tests=len(rows), p_holm=previous)
    return rows


class TestBank:
    """Memoize by actual paired differences and stratum order, including across budgets."""
    def __init__(self, repositories, root=WORK/'analysis/tests', options=None):
        self.repositories = list(repositories)
        self.root = root
        self.options = options if options is not None else OPTIONS
        self.used = set()

    def raw(self, delta, repos):
        check(delta.shape == (len(repos),) and len(repos) and np.isfinite(delta).all(),
              'Nonfinite or unpaired observations')
        key = digest([VERSION, self.options, repos, sha(delta.astype('<f8').tobytes())])
        path = self.root/f'{key}.json'
        if path.is_file():
            stored = read_json(path)
            check(stored['key'] == key and digest(stored['stats']) == stored['sha256'], path)
            result = stored['stats']
        else:
            result = statistics.inference(delta, repos, **self.options)
            save(path, dict(key=key, stats=result, sha256=digest(result)))
        check(result['n'] == len(repos) and result['delta'] == float(delta.mean())
              and result['wins']+result['ties']+result['losses'] == len(repos), key)
        self.used.add(key)
        return key, result

    def compare(self, left, right, values, *, scope='all', mask=None):
        a, b = (np.asarray(values[key], dtype=float) for key in (left, right))
        check(a.shape == b.shape == (len(self.repositories),) and np.isfinite([a,b]).all()
              and min(a.min(),b.min()) >= 0 and max(a.max(),b.max()) <= 1, (left, right))
        repos = self.repositories
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            check(mask.shape == a.shape and mask.any(), scope)
            repos = [r for r, keep in zip(repos, mask, strict=True) if keep]
            a, b = a[mask], b[mask]
        key, result = self.raw(a-b, repos)
        lo, hi = result['ci95_project_stratified_bootstrap']
        return dict(scope=scope, left=left, right=right, n=result['n'], delta_pp=100*result['delta'],
                    low_pp=100*lo, high_pp=100*hi, wins=result['wins'], ties=result['ties'],
                    losses=result['losses'], p_raw=result['p_two_sided_paired_randomization'],
                    test_id=key)

    def family(self, name, contrasts, values):
        return holm([self.compare(a, b, values) for a, b in contrasts], name)


def objective_contrasts():
    pairs = []
    for left, right in FAMILIES['rq3_objectives']:
        for seed in ('20261203', '20261204', 'mean'):
            pairs.append((f'{left}-{seed}', right if right == '0.6B' else f'{right}-{seed}'))
    check(len(pairs) == 9, 'Objective contrasts')
    return pairs
