"""Independent reimplementation of controlled1 NoF, limited to train and validation.

Uses the raw archived files directly. No imports from the retrieval, fusion,
graph, statistics or evaluation implementation. Labels enter after ranking.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/rghr/v1'
DEST = RUN / 'audit_nof'
CONTROL = RUN / 'rankings/controlled1'
BUNDLE = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1'
OFFICIAL = ROOT / 'results/baselines/20261122_ab_structure_v1/cases'
PREPARED = ROOT / 'results/b_lightweight/20261122_v1/inputs'
CHECKED = ('B0', 'P90', 'NoF')
FIELD = ('MAP', 'MRR', 'Top1', 'Top5', 'Top10', 'Top50', 'Recall10', 'Recall50')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sealed(path, value):
    data = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(',', ':')).encode()
    if path.exists():
        require(path.read_bytes() == data, f'Conflicting audit output: {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    with temp.open('xb') as handle:
        handle.write(data)
    temp.rename(path)


def is_test(path):
    *parents, name = path.lower().split('/')
    return bool(set(parents) & {'test', 'testing', 'tests'}) or name.startswith('test_') or name.endswith('_test.py')


def affine(value, high, low):
    return min(1., max(0., (value - low) / (high - low))) if high > low else 0.


def file_max(paths, index, scores):
    require(index.ndim == 2 and index.shape[1] == 3 and scores.shape == (len(index), 5)
            and np.isfinite(scores).all(), 'Invalid feature matrix')
    ids = index[:, 0]
    require(np.issubdtype(ids.dtype, np.integer) and ids.min() >= 0 and ids.max() < len(paths)
            and (index[:, 1] >= 1).all() and (index[:, 2] >= index[:, 1]).all(), 'Invalid chunk mapping')
    # Reduce contiguous segments after sorting, independently of production maximum.at.
    order = np.argsort(ids, kind='stable')
    counts = np.bincount(ids, minlength=len(paths))
    require((counts > 0).all(), 'Missing file evidence')
    offsets = counts.cumsum() - counts
    maxima = np.maximum.reduceat(scores[order][:, [0, 3]].astype(np.float64), offsets, axis=0)
    logic = maxima[:, 1]
    return maxima[:, 0], {p: affine(float(v), float(logic.max()), float(logic.min()))
                         for p, v in zip(paths, logic)}


def signals(paths, calls, logic):
    """Take the minimum caller outdegree among distinct cross-file edges."""
    known = set(paths)
    destinations, sources = defaultdict(set), defaultdict(set)
    for caller, _, target, _, _ in calls:
        require(caller in known and target in known and caller != target, 'Foreign or self edge')
        sources[target].add(caller)
        destinations[caller].add(target)
    head = set(paths[:50])
    stats = Counter(head=len(head))
    output = {}
    witnesses = []
    for dst in paths[:50]:
        role = is_test(dst)
        stats['test_head' if role else 'prod_head'] += 1
        incoming = sources[dst]
        l = logic[dst]
        k = len(incoming)
        best = min((len(destinations[s]) for s in incoming), default=0)
        def quality(outdegree, indegree):
            if not outdegree or not indegree:
                return 0.
            return 1. / math.sqrt(1 + math.log(outdegree) + math.log(indegree))
        def restricted(candidates):
            d = min((len(destinations[s]) for s in candidates), default=0)
            return l * quality(d, k)
        w = quality(best, k)
        if not role and w and l:
            winners = sorted(s for s in incoming if len(destinations[s]) == best)
            stats['supported'] += 1
            stats['test_winner_possible'] += int(any(is_test(s) for s in winners))
            stats['test_winner_required'] += int(all(is_test(s) for s in winners))
            stats['all_winners_outside'] += int(not head.intersection(winners))
            stats['all_callers_outside'] += int(not head.intersection(incoming))
            stats['one_out_winner'] += int(best == 1)
            stats['single_caller'] += int(k == 1)
            witnesses.append([dst, winners[0], len(winners), best, k, l, w])
        output[dst] = dict(NoF=l*w, unrestricted_L=l, linked_L=l*bool(k), degree_only=w,
                           in_only=l*quality(1, k), out_only=l*quality(best, 1),
                           test_sources=restricted(s for s in incoming if is_test(s)),
                           prod_sources=restricted(s for s in incoming if not is_test(s)),
                           head_sources=restricted(incoming & head))
    return output, stats, witnesses


def reproduce(source, evidence):
    """Fixed B membership. Preserve the full original tail for AB tie-breaking."""
    a, b = source['a'], source['b']
    paths = [row['file_path'] for row in b]
    for ranking in (a, b):
        require(len(set(paths)) == len(paths) == len(ranking) and
                {r['file_path'] for r in ranking} == set(paths), 'Inconsistent A/B candidates')
        require(all(row['rank'] == i+1 and math.isfinite(row['score'])
                    and (not i or row['score'] <= ranking[i-1]['score'])
                    for i, row in enumerate(ranking)), 'Historical scores are not sorted')
    limit = min(50, len(paths))
    head = paths[:limit]
    arank = {row['file_path']: i for i, row in enumerate(a)}
    original = {row['file_path']: row['score'] for row in b}
    anchors = source['anchor']
    require(set(anchors) == set(head) | {r['file_path'] for r in a[:limit]}, 'AB union drift')
    a_norm = {p: affine(a[arank[p]]['score'], a[0]['score'], a[limit-1]['score']) for p in anchors}
    brank = {p: i for i, p in enumerate(paths)}
    high, low = b[0]['score'], b[limit-1]['score']
    methods = ['B0', 'zero', 'P90', 'no_role', 'no_penalty', 'no_target_mask', *evidence[head[0]]]
    result = {}
    for method in methods:
        changed = {}
        for p in head:
            role = is_test(p)
            value = affine(original[p], high, low)
            if role and method not in ('B0', 'zero', 'no_role', 'no_penalty'):
                value *= 1. - .90
            if method not in ('B0', 'zero', 'P90') and (not role or method in ('no_role', 'no_target_mask')):
                value += .25 * evidence[p].get(method, evidence[p]['NoF'])
            changed[p] = original[p] if method == 'B0' else low + (high-low) * value
        ordered = sorted(head, key=lambda p: (-changed[p], brank[p]))
        top = {p: i for i, p in enumerate(ordered)}
        hi, lo = changed[ordered[0]], changed[ordered[-1]]
        prior = {p: .5*a_norm[p] + .5*affine(changed.get(p, original[p]), hi, lo) + .5*anchors[p]
                 for p in anchors}
        ab = sorted(anchors, key=lambda p: (-prior[p], top.get(p, brank[p]), arank[p], p))[:limit]
        result[method] = {'B': ordered, 'AB': ab, 'prior': {p: prior[p] for p in ab}}
    return result


def compare(actual, reference, name):
    for stage in ('B', 'AB'):
        require(actual[stage] == reference[stage], f'Ranking mismatch {name}/{stage}')
    require(list(actual['prior']) == list(reference['prior']) == actual['AB'], f'Prior order mismatch {name}')
    err = max(abs(v - reference['prior'][p]) for p, v in actual['prior'].items())
    require(err <= 1e-12, f'Prior mismatch {name} {err}')
    return err


def audit(meta):
    pos = meta['position']
    file = f'{pos:04d}.json'
    saved_path, old_path = CONTROL / file, PREPARED / file
    graph_path, feat = RUN / 'graphs' / (file + '.gz'), RUN / 'features' / file
    saved, source, receipt = read(saved_path), read(old_path), read(feat)
    data = graph_path.read_bytes()
    graph_sha = hashlib.sha256(data).hexdigest()
    require(sha(saved_path) == saved_path.with_suffix('.sha256').read_text().strip()
            and saved['provenance']['feature'] == sha(feat)
            and saved['provenance']['graph'] == graph_sha == graph_path.with_suffix('.sha256').read_text().strip()
            and receipt['reference'] == sha(old_path) and receipt['views'] == sha(RUN/'views'/file),
            f'Provenance mismatch {pos}')
    graph = json.loads(gzip.decompress(data))
    require(saved['meta'] == receipt['meta'] == meta and saved['status'] == 'ok'
            and all(source['sample'][k] == graph[k] == v for k, v in meta.items()), f'Identity mismatch {pos}')
    paths = [r['file_path'] for r in source['b']]
    require(set(paths) == set(graph['modules']) and len(paths) == receipt['files'], f'Graph pool differs {pos}')
    buf = feat.with_suffix('.npz').read_bytes()
    require(hashlib.sha256(buf).hexdigest() == receipt['npz'], f'Feature checksum {pos}')
    with np.load(io.BytesIO(buf), allow_pickle=False) as archive:
        q0, logic = file_max(paths, archive['index'], archive['scores'])
    max_error = max(abs(v + 1 - row['score']) for v, row in zip(q0.tolist(), source['b']))
    require(max_error < 2e-5, f'Feature file ID mismatch {pos}')
    evidence, coverage, witnesses = signals(paths, graph['calls'], logic)
    outcomes = reproduce(source, evidence)
    frozen_prior = read(BUNDLE / 'priors' / file)
    ref = read(OFFICIAL / f'{pos:04d}' / 'result.json')
    require(ref['source_hashes']['prepared_inputs'] == receipt['reference']
            and ref['baseline_id'] == 'ab_structure_v1' and ref['status'] == 'ok'
            and [r['file_path'] for r in ref['ranking']] == list(frozen_prior), 'Official prior mismatch')
    errs = {k: compare(outcomes[k], saved['methods'][k], f'{pos}/{k}') for k in CHECKED}
    errs['zero'] = compare(outcomes['zero'], outcomes['B0'], f'{pos}/zero')
    errs['official'] = compare(outcomes['B0'], {'B': paths[:50], 'AB': list(frozen_prior),
                                                'prior': frozen_prior}, f'{pos}/official')
    for stage in ('B', 'AB'):
        coverage[f'{stage}_changed_vs_P90'] += int(outcomes['NoF'][stage] != outcomes['P90'][stage])
        coverage[f'{stage}_new_vs_P90'] += len(set(outcomes['NoF'][stage]) - set(outcomes['P90'][stage]))
    coverage['reports_supported'] += int(bool(witnesses))
    coverage['reports_test_head'] += int(bool(coverage['test_head']))
    coverage['top1_test'] += int(is_test(paths[0]))
    return dict(meta=meta, coverage=coverage, witnesses=witnesses, errors=errs, q0_error=max_error,
                output={key: {s: v[s] for s in ('B','AB')} for key, v in outcomes.items() if key != 'zero'})


def metrics(paths, gold):
    hits = [i for i, p in enumerate(paths, 1) if p in gold]
    first = hits[0] if hits else 51
    top = [i for i in hits if i <= 10]
    return dict(MAP=sum(j/i for j, i in enumerate(top, 1))/len(gold), MRR=1/first if top else 0.,
                Top1=int(first <= 1), Top5=int(first <= 5), Top10=int(first <= 10), Top50=int(first <= 50),
                Recall10=len(top)/len(gold), Recall50=len(hits)/len(gold))


def evaluate(split, rows):
    labels = {r['position']: set(r['gold']) for r in read(BUNDLE/'splits'/f'{split}.json')}
    require(len(rows) == len(labels) and set(labels) == {r['meta']['position'] for r in rows}, 'Wrong denominator')
    coverage, outputs = Counter(), []
    for r in rows:
        gold = labels[r['meta']['position']]
        coverage.update(r['coverage'])
        coverage['gold_files'] += len(gold)
        coverage['gold_test'] += sum(map(is_test, gold))
        coverage['gold_head'] += len(gold & set(r['output']['B0']['B']))
        coverage['gold_supported'] += sum(w[0] in gold for w in r['witnesses'])
        outputs.append({k: {s: metrics(v[s], gold) for s in ('B','AB')} for k, v in r['output'].items()})
    previous = read(RUN/'evaluation'/f'controlled1_{split}.json')['methods']
    summary = {}
    for k in outputs[0]:
        summary[k] = {}
        for stage in ('B', 'AB'):
            scope = [o[k][stage] for o in outputs]
            d = [o[k][stage]['MAP'] - o['P90'][stage]['MAP'] for o in outputs]
            vals = {m: mean(x[m] for x in scope) for m in FIELD}
            if k in CHECKED:
                require(all(abs(vals[f] - previous[k][stage][f]) < 1e-12 for f in FIELD), f'Metric mismatch {k}')
            projects = defaultdict(list)
            for row, delta in zip(rows, d):
                projects[row['meta']['repository']].append(delta)
            vals.update(delta_P90=mean(d), wins=sum(x > 1e-12 for x in d), losses=sum(x < -1e-12 for x in d),
                        without_largest=mean(sorted(d)[:-1]), projects={p: mean(v) for p, v in projects.items()},
                        macro_delta=mean(mean(v) for v in projects.values()))
            summary[k][stage] = vals
    return {'split': split, 'n': len(rows), 'methods': summary, 'coverage': coverage,
            'prior_error': {k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']},
            'q0_error': max(r['q0_error'] for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=range(1,17), default=8)
    args = parser.parse_args()
    protocol = read(CONTROL/'protocol.json')
    require(protocol['family'] == 'endpoint', 'Wrong source family')
    implementation = {}
    for name, expected in protocol['code'].items():
        path = ROOT / ('scripts/experiments' if name == 'rghr_compare.py' else 'src/bug_localization') / name
        implementation[name] = sha(path) == expected
    print('Archived implementation checks', implementation, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split, count in (('train', 600), ('validation', 400)):
            t = time.monotonic()
            path = RUN / f'{split}.json'
            require(sha(path) == protocol['selection'][split] and len(read(path)) == count, 'Wrong split')
            rows = list(pool.map(audit, read(path)))
            summary = evaluate(split, rows)
            summary.update(production_code_matches=implementation, audit_code=sha(Path(__file__)))
            for row in rows:
                sealed(DEST / 'reports' / f"{row['meta']['position']:04d}.json", row)
            sealed(DEST / f'{split}.json', summary)
            print(split, count, 'verified', round(time.monotonic()-t, 2), 'seconds', summary['prior_error'], flush=True)


if __name__ == '__main__':
    main()
