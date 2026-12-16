"""Paired offline inference on sealed RGHR runs. Never used to score candidates."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.bm25 import ranking_metrics
from bug_localization.paired_statistics import inference
from bug_localization.rghr_graph import graph_path, load_graph

RUN = ROOT / 'results/rghr/v1'
DEST = RUN / 'stats'
BUNDLE = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')
SEEDS = ('20261203', '20261204')
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Top50', 'Recall@10', 'Recall@50')


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode() + b'\n'
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError('Output already exists with different contents: ' + str(path))
        return
    tmp = path.with_suffix('.part')
    tmp.write_bytes(raw)
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ranking(path, meta):
    raw = path.read_bytes()
    require(digest(raw) == path.with_suffix('.sha256').read_text().strip(), 'Changed ranking')
    item = json.loads(raw)
    require(item['meta'] == meta and item['status'] in ('ok', 'failed'), 'Unexpected metadata or status')
    return item


def abc_record(path, meta, run, method, split):
    row = read(path)
    sha = row.pop('record_sha256')
    require(digest(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()) == sha,
            'Invalid C checksum')
    require(all(row[k] == meta[k] for k in IDENTITY) and
            [row['lineage'][k] for k in ('run', 'method', 'split')] == [run, method, split],
            'Unpaired C record')
    require(set(row['seeds']) == set(SEEDS), 'Unpaired C seeds')
    return [checked(row['seeds'][s]['ABC'], row['seeds'][s]['status']) for s in SEEDS]


def checked(order, status):
    require(status in ('ok', 'failed') and isinstance(order, list) and
            (status == 'ok') == bool(order) and len(order) == len(set(order)) <= 50,
            'Invalid terminal ranking or budget')
    return order


def has_call(data):
    """Group by a B0 top-1 ↔ ranks 2..10 binding. Independent of target labels and method."""
    m, order = data
    if not order:
        return None
    path = graph_path(m['position'])
    if not path.is_file():
        return None
    graph_id = path.with_suffix('.sha256').read_text().strip()
    key = digest(json.dumps([m, order[:10], graph_id], sort_keys=True).encode())
    cached = DEST / 'call_groups' / f'{key}.json'
    if cached.exists():
        return read(cached)['linked']
    graph = load_graph(m['position'])
    require(all(graph[k] == m[k] for k in IDENTITY), 'Graph identity mismatch')
    seed, others = order[0], set(order[1:10])
    linked = any((a == seed and b in others) or (b == seed and a in others)
                 for a, _, b, *_ in graph['calls'])
    dump(cached, {'linked': linked, 'position': m['position'], 'graph_sha256': graph_id})
    return linked


def measures(order, gold):
    ten, fifty = (ranking_metrics(order, gold, k) for k in (10, 50))
    return [ten['average_precision_at_k'], ten['reciprocal_rank_at_k'], ten['top_1'], ten['top_5'],
            ten['top_10'], int(fifty['retrieved_gold_files'] > 0), ten['recall_at_k'], fifty['recall_at_k']]


def vector(values):
    return dict(zip(METRICS, np.asarray(values).tolist()))


def contrast(rows, baseline, method, stage, cfg):
    projects = [r['repository'] for r in rows]
    values = np.asarray([[[measures(order, r['gold']) for order in r[m][stage]]
                          for r in rows] for m in (baseline, method)], dtype=float)
    orig, proposal = values.mean(axis=2)
    change = proposal - orig
    ap = change[:, 0]
    result = inference(ap, projects, seed=cfg['seed'], repetitions=cfg['repetitions'])
    best = int(np.argmax(ap))
    result['delta_without_largest_gain'] = float(np.delete(ap, best).mean()) if len(ap) > 1 and ap[best] > 0 else result['delta']
    result['largest_gain_position'] = rows[best]['position'] if ap[best] > 0 else None
    result['ranking_changed_reports'] = sum(r[method][stage] != r[baseline][stage] for r in rows)
    result['actual_change_rate'] = result['ranking_changed_reports'] / len(rows)
    result['per_seed'] = {}
    for j, seed in enumerate(SEEDS if stage == 'ABC' else ('retrieval',)):
        one = values[1, :, j, 2] - values[0, :, j, 2]
        stats = {'baseline': vector(values[0, :, j].mean(axis=0)), 'method': vector(values[1, :, j].mean(axis=0)),
                 'corrected_top1': int((one > 0).sum()), 'broken_top1': int((one < 0).sum())}
        for k in (10, 50):
            delta = [(set(r[method][stage][j][:k]) & r['gold'], set(r[baseline][stage][j][:k]) & r['gold'])
                     for r in rows]
            stats[f'new_gold@{k}'] = sum(len(a-b) for a, b in delta)
            stats[f'lost_gold@{k}'] = sum(len(b-a) for a, b in delta)
        result['per_seed'][seed] = stats

    def group(indices):
        if not indices:
            return {'n': 0}
        return {'n': len(indices), 'baseline': vector(orig[indices].mean(axis=0)),
                'method': vector(proposal[indices].mean(axis=0)), 'difference': vector(change[indices].mean(axis=0))}

    result['overall'] = group(list(range(len(rows))))
    result['by_project'] = {p: group([i for i, repo in enumerate(projects) if repo == p]) for p in sorted(set(projects))}
    result['groups'] = {name: group([i for i, r in enumerate(rows) if predicate(r)]) for name, predicate in {
        'single': lambda r: len(r['gold']) == 1, 'multi': lambda r: len(r['gold']) > 1,
        'linked': lambda r: r['linked'] is True, 'unlinked': lambda r: r['linked'] is False,
        'unknown_graph': lambda r: r['linked'] is None,
        'common_success': lambda r: all(r[baseline][stage] + r[method][stage]),
        'changed': lambda r: r[method][stage] != r[baseline][stage]}.items()}
    result['failed'] = {m: [r['position'] for r in rows if not all(r[m][stage])] for m in (baseline, method)}

    def case(i):
        r = rows[i]
        return {**{k: r[k] for k in IDENTITY}, 'gold': sorted(r['gold']),
                'ap_delta': float(ap[i]), 'before': [x[:10] for x in r[baseline][stage]],
                'after': [x[:10] for x in r[method][stage]]}
    result['improvements'] = [case(i) for i in np.argsort(-ap, kind='stable')[:10] if ap[i] > 1e-12]
    result['regressions'] = [case(i) for i in np.argsort(ap, kind='stable')[:10] if ap[i] < -1e-12]
    result['paired_ap'] = [[r['position'], float(a), float(b)] for r, a, b in zip(rows, orig[:, 0], proposal[:, 0])]
    return result


def holm(tests):
    previous = 0.
    for i, result in enumerate(sorted(tests, key=lambda x: x['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (len(tests) - i) * result['p_two_sided_paired_randomization']))
        result['p_holm'] = previous


def check_confirmation(args):
    if args.split != 'test':
        return
    lock = read(RUN / 'freeze.json')
    require(args.run == lock['run'] and args.methods == [lock['method']] and args.baseline == 'B0',
            'Only the locked comparison may use the confirmation split')
    protocol = read(RUN / 'rankings' / args.run / 'protocol.json')
    require(protocol['methods'] == args.methods and protocol['family'] == lock['family'] and
            all(lock['code'].get(k) == v for k, v in protocol['code'].items()), 'Ranking lock mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('pilot', 'train', 'validation', 'test'), required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--methods', nargs='+', required=True)
    parser.add_argument('--baseline', default='B0')
    args = parser.parse_args()
    check_confirmation(args)
    cfg = read(ROOT / 'configs/experiments/rghr_v1.json')
    selection = read(RUN / f'{args.split}.json')
    split = 'train' if args.split == 'pilot' else args.split
    split_path = BUNDLE / f'splits/{split}.json'
    require(digest(split_path.read_bytes()) == read(BUNDLE / 'manifest.json')['files'][f'splits/{split}.json']['sha256'],
            'Frozen split changed')
    frozen = read(split_path)
    labels = {r['position']: r for r in frozen}
    positions = {m['position'] for m in selection}
    require(selection and len(positions) == len(selection) and positions <= labels.keys() and
            (args.split == 'pilot' or positions == labels.keys()), 'Incomplete selection')
    names = [args.baseline, *args.methods]
    require(len(set(names)) == len(names), 'Repeated method')
    def c_dir(method):
        return RUN / 'rerank' / ('frozen' if method == 'B0' else args.run) / method / args.split / 'cases'
    present = {name: sum((c_dir(name) / f'{n:04d}.json').is_file() for n in positions) for name in names}
    include_c = {m for m in args.methods if present[m] == present[args.baseline] == len(selection)}
    c_methods = include_c | ({args.baseline} if include_c else set())
    rows, groups = [], []
    for m in selection:
        n = m['position']
        label = labels[n]
        require(all(label[k] == m[k] for k in IDENTITY), 'Unpaired labels')
        path = RUN / 'rankings' / args.run / f'{n:04d}.json'
        item = ranking(path, m)
        groups.append((m, item['methods']['B0']['B'] if item['status'] == 'ok' else []))
        row = {**m, 'gold': set(label['gold'])}
        for name in names:
            data = item['methods'][name] if item['status'] == 'ok' else {'B': [], 'AB': []}
            row[name] = {k: [checked(data[k], item['status'])] for k in ('B', 'AB')}
            if name in c_methods:
                row[name]['ABC'] = abc_record(c_dir(name) / path.name, m,
                                               'frozen' if name == 'B0' else args.run, name, args.split)
                for ranking_c in row[name]['ABC']:
                    require(not ranking_c or set(ranking_c) == set(data['AB']), 'C pool changed')
        rows.append(row)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row, linked in zip(rows, pool.map(has_call, groups, chunksize=4)):
            row['linked'] = linked
    output = {'run': args.run, 'split': args.split, 'baseline': args.baseline,
              'scope': 'exploratory' if split != 'test' else 'frozen confirmation on previously observed corpus',
              'family': 'All requested methods and complete stages, paired MAP@10 only',
              'linked': 'B0 top-1 calls or is called by B0 ranks 2–10',
              'complete_abc': sorted(include_c), 'comparisons': {}}
    tests = []
    for name in args.methods:
        results = {}
        for stage in (('B', 'AB', 'ABC') if name in include_c else ('B', 'AB')):
            results[stage] = contrast(rows, args.baseline, name, stage, cfg)
            tests.append(results[stage])
        output['comparisons'][name] = results
    holm(tests)
    output['family_size'] = len(tests)
    fingerprint = digest(json.dumps([args.baseline, args.methods, sorted(include_c)], sort_keys=True).encode())[:12]
    target = DEST / args.run / f'{args.split}_{fingerprint}.json'
    dump(target, output)
    print(target)
    for name, comparisons in output['comparisons'].items():
        for stage, stats in comparisons.items():
            print(name, stage, stats['delta'], stats['ci95_project_stratified_bootstrap'], stats['p_holm'])


if __name__ == '__main__':
    main()
