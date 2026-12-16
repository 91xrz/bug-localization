"""Offline D1–D4. Labels and gold-conditioned controls stay outside retrieval."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
RUN = ROOT / 'results/rghr/v1'
OUT = RUN / 'diagnostics'
SPLITS = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1/splits'
AB = ROOT / 'results/baselines/20261122_ab_structure_v1'
B = ROOT / 'results/b_lightweight/20261122_v1'
IDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')
HISTORICAL = {990, 1053, 1233, 1270, 1335}
SEEDS = (1, 3, 5, 10)


def read(path):
    return json.loads(path.read_bytes())


def seal(path, obj):
    """Repeatable summaries are immutable, including completed per-report files."""
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2).encode() + b'\n'
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Changed output at {path}, choose a new version')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    temp.write_bytes(payload)
    temp.replace(path)


def records(split):
    partitions = ('train', 'validation') if split == 'cases' else ('train',)
    labels = {row['position']: row for name in partitions for row in read(SPLITS / f'{name}.json')}
    meta = (read(RUN / f'{split}.json') if split != 'cases' else [
        row for name in partitions for row in read(RUN / f'{name}.json') if row['position'] in HISTORICAL])
    ids = {row['position'] for row in meta}
    if not meta or len(ids) != len(meta) or not ids <= set(labels):
        raise ValueError('Expected distinct reports from allowed split')
    if split == 'train' and ids != set(labels) or split == 'cases' and ids != HISTORICAL:
        raise ValueError('Incomplete selection')
    for m in meta:
        n = m['position']
        label = labels[n]
        saved = read(AB / f'cases/{n:04d}/result.json')
        sources = read(B / f'inputs/{n:04d}.json')
        if any(x[k] != m[k] for x in (label, saved, sources['sample']) for k in IDS):
            raise ValueError(f'Identity mismatch at {n}')
        if saved['baseline_id'] != 'ab_structure_v1' or saved['status'] != 'ok' or label['status'] != 'ok':
            raise ValueError(f'Cannot silently drop any upstream failure at {n}')
        gold = set(label['gold'])
        if not gold or gold != set(saved['ground_truth']):
            raise ValueError(f'Label mismatch at {n}')
        order = [r['file_path'] for r in sources['b']]
        universe = set(order)
        ab = [r['file_path'] for r in saved['ranking']]
        if (universe != {r['file_path'] for r in sources['a']} or len(order) != len(universe)
                or len(set(ab)) != len(ab) or len(ab) != min(len(order), 50) or not set(ab) <= universe):
            raise ValueError(f'Inconsistent candidate ranges at {n}')
        yield m, gold, universe, {'B': order[:50], 'AB': ab}


def groups(order, gold):
    return {'miss50': gold - set(order[:50]), 'miss10': gold - set(order[:10]),
            'rank2_10': gold & set(order[1:10])}


def test_file(path):
    return any(p in {'test', 'tests', 'testing'} for p in path.split('/')[:-1]) or (
        path.rsplit('/', 1)[-1].startswith('test_') or path.endswith('_test.py'))


def counts(rows):
    total, out = Counter(), {'B': Counter(), 'AB': Counter()}
    projects = defaultdict(Counter)
    per_case = []
    for m, gold, universe, routes in rows:
        band = 'one' if len(gold) == 1 else 'two' if len(gold) == 2 else 'three_plus'
        for c in (total, projects[m['repository']]):
            c.update({'n': 1, band: 1, 'files': len(gold), 'out_of_scope_files': len(gold - universe),
                      'reports_with_out_of_scope': int(bool(gold - universe))})
        item = {**m, 'gold': sorted(gold), 'unavailable': sorted(gold - universe)}
        for name, order in routes.items():
            g = groups(order, gold)
            item[name] = {key: sorted(paths) for key, paths in g.items()}
            item[name]['top1'] = order[0]
            c = out[name]
            for key, paths in g.items():
                c[key] += len(paths)
                c[key + '_reports'] += int(bool(paths))
                c[key + '_available'] += len(paths & universe)
            c['hit1'] += int(order[0] in gold)
            c['wrong_test_top1'] += int(order[0] not in gold and test_file(order[0]))
            c['hit10'] += int(bool(gold & set(order[:10])))
            c['hit50'] += int(bool(gold & set(order[:50])))
        per_case.append(item)
    return {'D1': total, 'D1_projects': projects, 'D3': out, 'reports': per_case}


def directory(path):
    return path.rpartition('/')[0]


class Relations:
    """Use only edges between distinct files from the same candidate inventory."""
    def __init__(self, graph, universe):
        if set(graph['modules']) != universe:
            raise ValueError('Graph differs from retrieval inventory')
        self.g = {k: defaultdict(set) for k in ('out', 'in', 'import', 'imported_by', 'base', 'subclass')}
        for a, b, links in (
            ('out', 'in', ((r[0], r[2]) for r in graph['calls'])),
            ('import', 'imported_by', graph['imports']),
            ('base', 'subclass', graph['inherits'])):
            for src, dst in links:
                if src not in universe or dst not in universe:
                    raise ValueError('Edge outside snapshot')
                if src != dst:
                    self.g[a][src].add(dst)
                    self.g[b][dst].add(src)
        self.by_dir = defaultdict(set)
        self.by_degree = defaultdict(set)
        self.degree = {}
        for path in universe:
            self.by_dir[directory(path)].add(path)
            deg = sum(len(self.g[d].get(path, ())) for d in ('out', 'in'))
            self.degree[path] = deg
            self.by_degree[deg].add(path)

    def around(self, seeds):
        def step(xs, *names):
            return set().union(*(self.g[key].get(x, ()) for key in names for x in xs))
        out, inc = step(seeds, 'out'), step(seeds, 'in')
        calls = out | inc
        return {'out': out, 'in': inc, 'call': calls,
                'directed2': step(out, 'out') | step(inc, 'in'),
                'either2': step(calls, 'in', 'out') | calls,
                'import_out': step(seeds, 'import'), 'import_in': step(seeds, 'imported_by'),
                'import': step(seeds, 'import', 'imported_by'), 'inherit': step(seeds, 'base', 'subclass'),
                'same_dir': set().union(*(self.by_dir[directory(x)] for x in seeds)),
                'shared_callee': step(out, 'in'), 'shared_caller': step(inc, 'out')}


def pair_counts(relations, gold, universe, order):
    """Orient by earlier B rank, break unranked ties lexically. Count each pair once."""
    rank = {x: i for i, x in enumerate(order)}
    pairs = Counter()
    for a, b in itertools.combinations(sorted(gold, key=lambda p: (rank.get(p, 50), p)), 2):
        pairs['n'] += 1
        if not {a, b} <= universe:
            continue
        pairs['available'] += 1
        around = relations.around({a})
        for name, targets in around.items():
            pairs[name] += int(b in targets)
        pairs['only2'] += int(b in around['either2'] - around['call'])
    return pairs


def matched_controls(relations, seeds, gold, universe, order, nearby):
    """Exact expectations under uniform draws, matched without using any test data."""
    positives = (gold & universe) - seeds
    negatives = universe - gold - seeds
    wrong = negatives & set(order[:50])
    result = defaultdict(Counter)
    for target in sorted(positives):
        controls = {'all': negatives, 'wrong50': wrong,
                    'same_dir': relations.by_dir[directory(target)] & negatives,
                    'degree': relations.by_degree[relations.degree[target]] & negatives}
        for control, pool in controls.items():
            c = result[control]
            c['targets'] += 1
            if not pool:
                continue
            c['matched'] += 1
            for key in ('out', 'in', 'call', 'either2', 'import', 'inherit'):
                c[key + '_positive'] += int(target in nearby[key])
                c[key + '_null_sum'] += len(pool & nearby[key]) / len(pool)
    return result


def diagnose(row, graph):
    m, gold, universe, orders = row
    rel = Relations(graph, universe)
    d2 = pair_counts(rel, gold, universe, orders['B'])
    d3 = defaultdict(Counter)
    d4 = {}
    detail = {}
    for route, order in orders.items():
        if m['position'] in HISTORICAL:
            detail[route] = {'top10': order[:10], 'gold_rank': {
                path: order.index(path) + 1 if path in order else None for path in sorted(gold)},
                'links': [r for r in graph['calls'] if (r[0] in order[:10] and r[2] in gold)
                          or (r[2] in order[:10] and r[0] in gold)][:40]}
        for k in SEEDS:
            seeds = set(order[:k])
            nearby = rel.around(seeds)
            for name, files in groups(order, gold).items():
                c = d3[f'{route}/{k}/{name}']
                remaining = (files & universe) - seeds
                c['total'] += len(files)
                c['available_nonseed'] += len(remaining)
                c['reports_with_nonseed'] += int(bool(remaining))
                for kind, neighbors in nearby.items():
                    c[kind] += len(neighbors & remaining)
                for kind in ('out', 'in', 'call', 'either2', 'import'):
                    c[kind + '_reports'] += int(bool(nearby[kind] & remaining))
                c['only2'] += len((nearby['either2'] - nearby['call']) & remaining)
                c['test_seed_out'] += len(rel.around({p for p in seeds if test_file(p)})['out'] & remaining)
            controls = matched_controls(rel, seeds, gold, universe, order, nearby)
            for kind, values in controls.items():
                d4[f'{route}/{k}/{kind}'] = values
    return {'position': m['position'], 'D2_pairs': d2,
            'D2_reports': {k: int(v > 0) for k, v in d2.items()}, 'D3': d3, 'D4': d4, 'detail': detail}


def graph_summary(split):
    from bug_localization.rghr_graph import load_graph
    summary = {'D2_pairs': Counter(), 'D2_reports': Counter(), 'D3': defaultdict(Counter),
               'D4': defaultdict(Counter), 'n': 0, 'positions': []}
    pending = []
    for row in records(split):
        m, gold, universe, orders = row
        n = m['position']
        dest = OUT / 'graph_cases' / f'{n:04d}.json'
        graph_path = RUN / f'graphs/{n:04d}.json.gz'
        if not graph_path.exists():
            pending.append(n)
            continue
        identity = hashlib.sha256(json.dumps([m, sorted(gold), sorted(universe), orders],
                                             sort_keys=True).encode()).hexdigest()
        graph_id = hashlib.sha256(graph_path.read_bytes()).hexdigest()
        if graph_id != graph_path.with_suffix('.sha256').read_text().strip():
            raise ValueError(f'Graph checksum changed for {n}')
        if dest.exists():
            data = read(dest)
            if data['identity'] != identity or data['graph_sha256'] != graph_id:
                raise ValueError(f'Stale diagnosis for {n}')
        else:
            graph = load_graph(n)
            if any(graph[k] != m[k] for k in IDS):
                raise ValueError(f'Graph metadata mismatch for {n}')
            data = diagnose(row, graph)
            data.update(identity=identity, graph_sha256=graph_id)
            seal(dest, data)
        for key in ('D2_pairs', 'D2_reports'):
            summary[key].update(data[key])
        for key in ('D3', 'D4'):
            for name, values in data[key].items():
                summary[key][name].update(values)
        summary['n'] += 1
        summary['positions'].append(n)
    if pending:
        print(f"{summary['n']} ready, {len(pending)} pending. No partial scores published.")
        return
    seal(OUT / f'{split}_graph.json', summary)
    print(json.dumps({k: summary[k] for k in ('n', 'D2_pairs', 'D2_reports')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'pilot', 'cases'), default='train')
    parser.add_argument('--graph', action='store_true')
    args = parser.parse_args()
    if args.graph:
        return graph_summary(args.split)
    summary = counts(records(args.split))
    seal(OUT / f'{args.split}_ranks.json', summary)
    print(json.dumps({k: summary[k] for k in ('D1', 'D3')}, indent=2))


if __name__ == '__main__':
    main()
