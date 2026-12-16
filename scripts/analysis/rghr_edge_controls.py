"""Post-confirmation mechanism audit. The only inputs are training and development reports."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import json
import math
from pathlib import Path
import time

import numpy as np

from audit_rghr_nof import (BUNDLE, CONTROL, PREPARED, RUN, compare, file_max,
                            metrics, read, reproduce, require, sealed, sha)
from rghr_statistics import holm, inference
from bug_localization.rghr_ground import rewire

OUT = RUN / 'stats' / 'nof_edges'
DRAWS = 5
SEED = 20261215


def degrees(edges):
    return Counter(a for a, _ in edges), Counter(b for _, b in edges)


def support(edges, n):
    """Compute NoF weights with the tested graph's own degrees."""
    out, inc = degrees(edges)
    best = np.zeros(n)
    for a, b in edges:
        if b < n:
            best[b] = max(best[b], 1 / math.sqrt(1 + math.log(out[a]) + math.log(inc[b])))
    return best


def perturb(edges, n, seed):
    swaps = rewire(edges, seed)
    require(degrees(swaps) == degrees(edges) and all(i != j for i, j in swaps), 'Degree drift')
    perm = np.random.default_rng(seed).permutation(n).tolist()
    renamed = {(perm[i], perm[j]) for i, j in edges}
    return {'degree': swaps, 'permutation': renamed}


def rank(meta):
    name = f"{meta['position']:04d}.json"
    graph = RUN / 'graphs' / (name + '.gz')
    feat = RUN / 'features' / name
    source = PREPARED / name
    saved = CONTROL / name
    ref, receipt = read(saved), read(feat)
    require(sha(saved) == saved.with_suffix('.sha256').read_text().strip()
            and meta == ref['meta'] == receipt['meta']
            and ref['provenance']['graph'] == sha(graph)
            and ref['provenance']['feature'] == sha(feat)
            and receipt['reference'] == sha(source) and sha(feat.with_suffix('.npz')) == receipt['npz'],
            'Input mismatch')
    identity = [sha(Path(__file__)), sha(saved), sha(Path(__file__).with_name('audit_rghr_nof.py')),
                sha(Path(__file__).parents[2] / 'src/bug_localization/rghr_ground.py')]
    dest = OUT / 'ranks' / name
    if dest.exists():
        old = read(dest)
        require(old['identity'] == identity and old['meta'] == meta and
                sha(dest) == dest.with_suffix('.sha256').read_text().strip(), 'Invalid saved control')
        return old
    g = json.loads(gzip.decompress(graph.read_bytes()))
    x = read(source)
    paths = [r['file_path'] for r in x['b']]
    ids = {p: i for i, p in enumerate(paths)}
    with np.load(io.BytesIO(feat.with_suffix('.npz').read_bytes()), allow_pickle=False) as a:
        _, logic = file_max(paths, a['index'], a['scores'])
    edges = {(ids[u], ids[v]) for u, _, v, *_ in g['calls']}
    h = min(len(paths), 50)
    evidence = {p: {} for p in paths[:h]}
    def add(label, weights):
        for j, p in enumerate(paths[:h]):
            evidence[p][label] = float(weights[j]) * logic[p]
    add('NoF', support(edges, h))
    # A complete directed graph within each immediate directory, no self loops.
    dirs = [p.rpartition('/')[0] for p in paths]
    counts = Counter(dirs)
    add('directory', [1 / math.sqrt(1 + 2*math.log(counts[d]-1)) if counts[d] > 1 else 0.
                      for d in dirs[:h]])
    retained = []
    for r in range(DRAWS):
        for kind, graph_edges in perturb(edges, len(paths), SEED + meta['position'] + 10000*r).items():
            add(f'{kind}{r}', support(graph_edges, h))
            if kind == 'degree' and edges:
                retained.append(len(graph_edges & edges)/len(edges))
    ranks = reproduce(x, evidence)
    compare(ranks['NoF'], ref['methods']['NoF'], name)
    result = dict(meta=meta, identity=identity, retained=retained,
                  output={k: {s: ranks[k][s] for s in ('B', 'AB')} for k in evidence[paths[0]]})
    sealed(dest, result)
    with dest.with_suffix('.sha256').open('x') as f:
        f.write(sha(dest))
    return result


def evaluate(split, rows):
    labels = {r['position']: set(r['gold']) for r in read(BUNDLE/'splits'/f'{split}.json')}
    require(len(rows) == len(labels) and set(labels) == {r['meta']['position'] for r in rows}, 'Denominator')
    repos = [r['meta']['repository'] for r in rows]
    results = {}
    for control in ('degree', 'permutation', 'directory'):
        variants = [control] if control == 'directory' else [control+str(i) for i in range(DRAWS)]
        for stage in ('B', 'AB'):
            def values(k):
                return [metrics(r['output'][k][stage], labels[r['meta']['position']]) for r in rows]
            real = values('NoF')
            null = [values(k) for k in variants]
            diffs = np.array([m['MAP'] for m in real]) - np.mean([[m['MAP'] for m in v] for v in null], axis=0)
            stats = inference(diffs, repos, seed=SEED, repetitions=20000)
            stats['actual'] = {k: float(np.mean([m[k] for m in real])) for k in real[0]}
            stats['control'] = {k: float(np.mean([m[k] for v in null for m in v])) for k in real[0]}
            stats['replicate_MAP'] = [float(np.mean([m['MAP'] for m in v])) for v in null]
            results[f'{stage}-{control}'] = stats
    holm(results.values())
    return {'split': split, 'draws': DRAWS, 'seed': SEED, 'n': len(rows), 'tests': results,
            'average_edge_retention': float(np.mean([x for row in rows for x in row['retained']]))}


if __name__ == '__main__':
    with ProcessPoolExecutor(10) as pool:
        for split, count in [('train', 600), ('validation', 400)]:
            start = time.monotonic()
            manifest = RUN / f'{split}.json'
            require(sha(manifest) == read(CONTROL/'protocol.json')['selection'][split]
                    and len(read(manifest)) == count, 'Wrong split')
            rows = list(pool.map(rank, read(manifest)))
            result = evaluate(split, rows)
            sealed(OUT / f'{split}.json', result)
            print(split, len(rows), time.monotonic()-start, result['average_edge_retention'], flush=True)
            for k, v in result['tests'].items():
                print(k, v['control']['MAP'], v['delta'], v['ci95_project_stratified_bootstrap'], v['p_holm'], flush=True)
