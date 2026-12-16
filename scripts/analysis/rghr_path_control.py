"""Fixed B50 counterfactual for the role heuristic. No search or test interface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from audit_rghr_nof import CONTROL, PREPARED, compare, sha
from rghr_statistics import (BUNDLE, DEST, IDENTITY, RUN, dump, holm, inference,
                             measures, ranking, read, require, vector)
from bug_localization.rghr import Ranking
import numpy as np

OUT = DEST / 'role_zero'
ARMS = ('B0', 'P90', 'zero_test')


def score(meta):
    filename = f"{meta['position']:04d}.json"
    base = PREPARED / filename
    ref = ranking(CONTROL / filename, meta)
    receipt = RUN / 'features' / filename
    require(sha(receipt) == ref['provenance']['feature'] and
            sha(base) == read(receipt)['reference'] and ref['status'] == 'ok', 'Provenance')
    x = read(base)
    require(all(x['sample'][k] == v for k, v in meta.items()), 'Identity')
    r = Ranking(x)
    result = {}
    for arm, penalty in zip(ARMS, (0., .9, 1.)):
        raw = r.h if arm == 'B0' else r.bounded(r.head*(1-penalty*r.tests))
        record = r.result(raw, True)
        if arm != 'zero_test':
            compare(record, ref['methods'][arm], arm)
        result[arm] = {k: record[k] for k in ('B', 'AB')}
    return dict(meta=meta, ranks=result)


def evaluate(split, rows):
    labels = {m['position']: m for m in read(BUNDLE / f'splits/{split}.json')}
    require(len(rows) == len(labels) and {r['meta']['position'] for r in rows} == set(labels), 'Size')
    repos, gold = [], []
    for r in rows:
        m = r['meta']
        label = labels[m['position']]
        require(all(m[k] == label[k] for k in IDENTITY), 'Unpaired label')
        repos.append(m['repository'])
        gold.append(set(label['gold']))
    report = {}
    for stage in ('B', 'AB'):
        metrics = {arm: np.array([measures(r['ranks'][arm][stage], g)
                                  for r, g in zip(rows, gold)]) for arm in ARMS}
        delta = metrics['P90'][:, 0] - metrics['zero_test'][:, 0]
        stats = inference(delta, repos, seed=20261215, repetitions=20000)
        stats['means'] = {arm: vector(scores.mean(axis=0)) for arm, scores in metrics.items()}
        report[stage] = stats
    holm(report.values())
    return dict(split=split, n=len(rows), comparisons=report, source=sha(Path(__file__)))


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        for split, n in [('train', 600), ('validation', 400)]:
            start = time.monotonic()
            path = RUN / f'{split}.json'
            meta = read(path)
            require(len(meta) == n and sha(path) == read(CONTROL/'protocol.json')['selection'][split], 'Split')
            rows = list(pool.map(score, meta))
            result = evaluate(split, rows)
            dump(OUT / f'{split}.json', result)
            print(split, round(time.monotonic()-start, 3), flush=True)
            for stage, s in result['comparisons'].items():
                print(stage, [s['means'][a]['MAP@10'] for a in ARMS], s['delta'],
                      s['ci95_project_stratified_bootstrap'], s['p_holm'],
                      [s[k] for k in ('wins', 'ties', 'losses')], flush=True)
