"""Cache four knowledge levels and screen fixed B50 variants on training only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np

from rghr_prepare import BUNDLE, OUT, REF, ROOT, read, save, sha
from bug_localization.rghr import Ranking
from bug_localization.rghr_graph import graph_path, load_graph
from bug_localization.rghr_knowledge import CACHE, VERSION, knowledge, load_knowledge, path_digest

INPUTS = ROOT / 'results/b_lightweight/20261122_v1/inputs'
SCREEN = CACHE / 'training_screen'


def process(meta):
    t0 = time.monotonic()
    n = meta['position']
    file = f'{n:04d}.json'
    source_path = INPUTS / file
    gen_path = REF / 'generation' / file
    gen = read(gen_path)
    if any(gen['sample'][k] != v for k, v in meta.items()):
        raise ValueError('Generation identity mismatch')
    if gen.get('generation_error'):
        save(CACHE / 'failures' / file, {'meta': meta, 'status': 'failed',
             'reason': gen['generation_error'], 'generation': sha(gen_path)})
        return n, 'upstream_generation_failure'
    source = read(source_path)
    if any(source['sample'][k] != v for k, v in meta.items()):
        raise ValueError('Knowledge and historical query identity mismatch')
    paths = [r['file_path'] for r in source['b']]
    archive = CACHE / f'{n:04d}.npz'
    receipt = CACHE / file
    checks = dict(meta=meta, version=VERSION, generation=sha(gen_path),
                  reference=sha(source_path), path_digest=path_digest(paths),
                  graph=graph_path(n).with_suffix('.sha256').read_text().strip())
    if receipt.exists():
        info = read(receipt)
        if any(info[k] != v for k, v in checks.items()):
            raise ValueError('Knowledge inputs differ from cached metadata')
        load_knowledge(n, paths)
        return n, 'cached'
    graph = load_graph(n)
    if any(graph[k] != v for k, v in meta.items()):
        raise ValueError('Missing valid graph or hypothesis')
    t = time.monotonic()
    values = knowledge(graph, paths, gen['hypothesis'])
    compute = time.monotonic() - t
    buf = io.BytesIO()
    np.savez_compressed(buf, **values)
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    if archive.exists():
        if sha(archive) != digest:
            raise ValueError('Orphaned archive differs from current output')
    else:
        tmp = archive.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('xb') as stream:
            stream.write(raw)
        os.link(tmp, archive)
        tmp.unlink()
    save(receipt, {**checks, 'npz': digest, 'bytes': len(raw), 'seconds': time.monotonic() - t0,
                   'compute_seconds': compute, 'files': len(paths)})
    checked = load_knowledge(n, paths)
    if any(not np.array_equal(checked[k], v) for k, v in values.items()):
        raise ValueError('Knowledge values changed after serialization')
    return n, round(time.monotonic() - t0, 3)


def screen(meta):
    n = meta['position']
    file = f'{n:04d}.json'
    out = SCREEN / file
    source = read(INPUTS / file)
    if any(source['sample'][k] != v for k, v in meta.items()):
        raise ValueError('Unexpected ranking input')
    r = Ranking(source)
    scores = load_knowledge(n, r.paths)
    baseline = r.result()
    reference = read(BUNDLE / 'priors' / file)
    if baseline['AB'] != list(reference) or baseline['prior'] != reference:
        raise ValueError('Frozen baseline drift')
    results = {'B0': baseline}
    for w in (.1, .25):
        for k, views in scores.items():
            support = views.mean(axis=0, dtype=float)
            results[f'{k}@{w}'] = r.result(r.bounded(r.head + w * support), fixed=True)
        results[f'R_path@{w}'] = r.result(r.bounded(r.head * (1. - w * r.tests)), fixed=True)
    save(out, {'meta': meta, 'methods': {k: {s: v[s] for s in ('B', 'AB')} for k, v in results.items()}})
    return n


def evaluate(split, metas):
    """Only called after all ranks are saved. No labels in process() or screen()."""
    if split not in ('pilot', 'train'):
        raise ValueError('Only training screens are allowed')
    from run_b_lightweight import metrics
    gold = {m['position']: set(m['gold']) for m in read(BUNDLE / 'splits/train.json')}
    records = []
    for m in metas:
        position = m['position']
        item = read(SCREEN / f'{position:04d}.json')
        if item['meta'] != m:
            raise ValueError('Mismatched saved ranking')
        target = gold[position]
        def one(ranking):
            values = metrics(ranking, target)
            values['Hit@5'] = int(bool(set(ranking[:5]) & target))
            return values
        records.append({'position': position, 'repository': m['repository'], 'gold_count': len(target),
                        'results': {key: {s: one(rank) for s, rank in result.items()}
                                    for key, result in item['methods'].items()}})
    summary = {}
    for key in records[0]['results']:
        summary[key] = {}
        for stage in ('B', 'AB'):
            vals = [r['results'][key][stage] for r in records]
            pairs = [(r['results'][key][stage], r['results']['B0'][stage]) for r in records]
            gains = np.array([a['MAP@10'] - b['MAP@10'] for a, b in pairs])
            projects = sorted({r['repository'] for r in records})
            by_project = {p: float(np.mean([d for d, r in zip(gains, records) if r['repository'] == p]))
                          for p in projects}
            summary[key][stage] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            summary[key][stage].update(delta=float(np.mean(gains)), project_gains=by_project,
                       macro_delta=float(np.mean(list(by_project.values()))),
                       wins=int((gains > 0).sum()), ties=int((gains == 0).sum()), losses=int((gains < 0).sum()),
                       fixed=sum(a['Hit@1'] > b['Hit@1'] for a, b in pairs),
                       broken=sum(a['Hit@1'] < b['Hit@1'] for a, b in pairs))
    save(SCREEN / f'{split}_metrics.json', {'split': split, 'n': len(records), 'summary': summary, 'rows': records})
    for k, values in summary.items():
        print(k, *(f"{s}={v['MAP@10']:.6f} ({v['delta']:+.6f})" for s, v in values.items()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', nargs='+', choices=('pilot', 'train', 'validation', 'test'))
    parser.add_argument('--workers', type=int, default=12, choices=range(1, 17))
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--lock-sha256')
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    SCREEN.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as executor:
        for split in args.split:
            started = time.monotonic()
            path = OUT / f'{split}.json'
            if split == 'test':
                from build_rghr_graph import frozen_test
                metas = frozen_test(args.lock, args.lock_sha256, extra=(Path(__file__),
                                         ROOT / 'src/bug_localization/rghr_knowledge.py'))
            else:
                if sha(path) != read(OUT / 'selection_audit.json')[split]:
                    raise ValueError('Unexpected selection')
                metas = read(path)
            for i, result in enumerate(executor.map(process, metas), 1):
                if i % 25 == 0 or i == len(metas):
                    print(split, i, result, round(time.monotonic() - started, 2), flush=True)
            cached_seconds = time.monotonic() - started
            if split in ('pilot', 'train'):
                list(executor.map(screen, metas))
                evaluate(split, metas)
            save(CACHE / f'{split}_cost_{time.time_ns()}.json',
                 {'selection': sha(path), 'n': len(metas), 'split': split, 'version': VERSION,
                  'args': {'workers': args.workers, 'splits': args.split}, 'script_sha': sha(Path(__file__)),
                  'cache_seconds': cached_seconds, 'total_seconds': time.monotonic() - started})


if __name__ == '__main__':
    main()
