"""Read sealed rankings, join external labels only here, then estimate paired differences.

No import from this module is necessary or allowed in any inference entrypoint.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rghr2_metrics import (CFG, OUT, ROOT, EXTERNAL, predictions, measures, vector,
                           read, save, check, sha, holm, ident, test_role)
from rghr2_data import OLD, manifest, generation
from rghr_statistics import SEEDS, IDENTITY, checked, contrast
import rghr_rerank as rg

LOCK_ID = 'd448c70f424c43c9518302bc38fa02c4eda04f7f22f4f03b4b1386a680d8c2cc'
DEST = OUT / 'stats'
DEV_C = {
    'B0': (OLD, 'frozen'), 'NoF': (OLD, 'controlled1'), 'P90': (OLD, 'controlled1'),
    'P90_Aligned': (OUT, 'guard1'), 'P90_Edge': (OUT, 'guard1'),
    **{k: (OUT, 'trace1') for k in ('Edge', 'Trace', 'P90_halfEdge', 'P90_Trace', 'BandTrace')},
}


def protocol():
    p = OUT / 'protocol.json'
    check(sha(p) == LOCK_ID, 'External protocol changed')
    lock = read(p)
    check(all(sha(ROOT / f) == v for f, v in lock['code'].items()), 'Locked implementation')
    for k, v in lock['external'].items():
        f = OUT / 'manifests' / ('lca_body.json' if k == 'lca' else 'bb.json')
        check(sha(f) == v['manifest'] and [sha(generation(k, m)) for m in manifest(k)] == v['generation'],
              'External pairing')
    return lock


def include_c(rows, split, lock):
    external = split in EXTERNAL
    methods = lock['abc'] if external else list(DEV_C)
    if external:
        folder = OUT / 'external_c' / split
        audit = rg.sealed(folder / 'audit.json')
        check(audit['n'] == len(rows) and audit['lock'] == LOCK_ID and audit['methods'] == methods, 'C audit')
    costs = {}
    for name in methods:
        if not external:
            source, run = DEV_C[name]
            branch = source / 'rerank' / run / name / split
            receipt = rg.sealed(branch / ('audit.json' if source == OLD else 'summary.audit.json'))
            check(receipt['status'] == 'passed' and receipt['reports'] == len(rows) and
                  sha(branch / 'summary.json') == receipt['summary_sha256'], 'C audit')
            reference = rg.sealed(branch / 'summary.json')
        totals = Counter()
        failures = Counter()
        peak = 0.
        for i, row in enumerate(rows):
            f = f"{row['position']:04d}.json"
            if external:
                path = folder / name / f
                check(sha(path) == audit['files'][name][i], 'Unaudited case')
                rec = rg.sealed(path)
                line = rec['lineage']
                check(line['lock'] == LOCK_ID and line['method'] == name and line['position'] == row['position']
                      and line['upstream'] == sha(OUT / 'rankings/trace1' / split / f) and
                      line['implementation'] == sha(ROOT/'scripts/experiments/rghr2_external_c.py'), 'C lineage')
                peak = max(peak, rec['peak_mib'])
                totals.update(seconds=rec['seconds'])
            else:
                rec = rg.sealed(branch / 'cases' / f)
                check(all(rec[k] == row[k] for k in IDENTITY) and rec['lineage']['method'] == name
                      and rec['lineage']['run'] == (run if source == OLD else run+'/swe')
                      and rec['lineage']['split'] == split and rec['AB'] == row[name]['AB'][0], 'C pairing')
            check(set(rec['seeds']) == set(SEEDS), 'Seed drift')
            ranks = []
            for seed in SEEDS:
                data = rec['seeds'][seed]
                if data['status'] != 'ok':
                    failures[data['reason']] += 1
                order = checked(data['ABC'], data['status'])
                check(not order or set(order) == set(row[name]['AB'][0]), 'C membership changed')
                ranks.append(order)
                if external:
                    totals.update(data['cost'])
            row[name]['ABC'] = ranks
        if not external:
            actual = vector(np.mean([measures(order, r['gold']) for r in rows for order in r[name]['ABC']], axis=0))
            check(all(abs(x - reference['metrics'][key]) < 1e-12 for key, x in actual.items()), 'C summary')
            totals.update(reference['cost'])
        costs[name] = dict(cost=dict(totals), failures_per_seed=dict(failures), peak_mib=peak or None)
    return costs


def load_rows(split, lock, with_c=False):
    meta, ranked, gold = predictions(split, 'trace1')
    rows = []
    names = list(ranked[0])
    if split in EXTERNAL:
        check(names == lock['arms'], 'External methods')
    for m, pred, targets in zip(meta, ranked, gold, strict=True):
        tag = ident(split, m)
        source = OUT/'evidence'/(tag+'.json')
        tr = read(OUT/'traces'/(tag+'.json'))
        check(sha(source) == tr['source'] == source.with_suffix('.sha256').read_text().strip(), 'Trace checksum')
        graph = read(source)
        check(graph['paths'] == pred['B0']['B'] and graph['meta'] == m, 'Pairing')
        is_test = {x for x in targets if test_role(x)}
        row = {**{k: m[k] for k in IDENTITY}, 'gold': targets, 'tests': is_test,
               'linked': any(i < 10 for i, j in graph['top_edges']),
               'precise': bool(max(tr['strength']['Exact'])), 'witness': tr['counts']}
        if split in EXTERNAL:
            base = OUT / 'external' / tag
            prefix = 'lca/lca_py_formatted' if split == 'lca' else ''
            sm = ROOT / 'repos' / prefix / m['repository'] / m['before_fix_sha'] / 'snapshot.json'
            info = read(base / 'receipt.json')
            check(sha(sm) == info['snapshot'] and sha(base/'base.json') == info['files']['base.json'], 'Inventory')
            inventory = read(base / 'base.json')['inventory']
            known = read(sm)['files']
            check(all(known[p] == v for p, v in inventory.items()), 'Hash changed')
            row.update(existing=targets & known.keys(), eligible=targets & inventory.keys())
        for name in names:
            row[name] = {k:[pred[name][k]] for k in ('B','AB')}
            if name in ('BandTrace','BandRole'):
                check(set(pred[name]['B'][:10]) == set(pred['B0']['B'][:10]), 'Band drift')
        rows.append(row)
    check(len(rows) == CFG['reports'][split], 'Denominator')
    costs = include_c(rows, split, lock) if with_c else {}
    return names, rows, costs


def role_report(names, rows, stages):
    external = 'eligible' in rows[0]
    buckets = {
        'all': lambda r: True, 'with_test': lambda r: bool(r['tests']),
        'no_test': lambda r: not r['tests'], 'only_test': lambda r: r['gold'] == r['tests'],
        'mixed': lambda r: bool(r['tests']) and r['gold'] != r['tests'],
        'edge': lambda r: r['linked'], 'no_edge': lambda r: not r['linked'],
        'exact': lambda r: r['precise'], 'no_exact': lambda r: not r['precise'],
        'consistent': lambda r: r['witness'].get('consistent', 0) > 0,
        'conflict': lambda r: r['witness'].get('conflict', 0) > 0,
        'single': lambda r: len(r['gold']) == 1, 'multi': lambda r: len(r['gold']) > 1,
    }
    if external:
        buckets.update(eligible_test=lambda r: bool(r['tests'] & r['eligible']),
                       existing_test=lambda r: bool(r['tests'] & r['existing']))
    for p in sorted({r['repository'] for r in rows}):
        buckets['repo/'+p] = lambda r, project=p: r['repository'] == project
    counts = {k: sum(1 for r in rows if pred(r)) for k, pred in buckets.items()}
    idx = {k: [i for i, r in enumerate(rows) if pred(r)] for k, pred in buckets.items() if counts[k]}
    sets = {'test': [r['tests'] for r in rows], 'other': [r['gold']-r['tests'] for r in rows]}
    if external:
        for scope in ('existing','eligible'):
            for role in ('test','other'):
                sets[scope+'_'+role] = [r[scope] & g for r, g in zip(rows, sets[role])]
    targets = {k: sum(map(len, v)) for k, v in sets.items()}
    results = {}
    for stage in stages:
        for name in names:
            if stage not in rows[0][name]:
                continue
            results.setdefault(name, {})
            ranks = [r[name][stage] for r in rows]
            mat = np.asarray([[measures(order, r['gold']) for order in orders]
                              for orders,r in zip(ranks, rows)], dtype=float).mean(axis=1)
            if name == 'B0':
                ref = mat
            ap = mat[:,0] - ref[:,0]
            groups = {key: dict(means=vector(mat[sub].mean(axis=0)), delta=float(ap[sub].mean()),
                               wins=int((ap[sub] > 1e-12).sum()), losses=int((ap[sub] < -1e-12).sum()))
                      for key, sub in idx.items()}
            hits = {}
            for group, gold in sets.items():
                hits[group] = {}
                for k in (1, 5, 10, 50):
                    hit = sum(len(set(order[:k]) & g)/len(orders) for orders, g in zip(ranks, gold) for order in orders)
                    hits[group][k] = dict(hits=hit, recall=hit/targets[group] if targets[group] else None)
            results[name][stage] = dict(groups=groups, micro=hits)
    return dict(counts=counts, targets=targets, methods=results)


def clustered(stats):
    """Report-weighted resampling of whole repositories, useful with many singletons."""
    projects = list(stats['projects'].values())
    rng = np.random.default_rng(CFG['seed'])
    pick = rng.integers(len(projects), size=(CFG['repetitions'], len(projects)))
    n = np.array([p['n'] for p in projects])
    total = n * np.array([p['delta'] for p in projects])
    stats['ci95_project_cluster_resampling'] = np.quantile(
        total[pick].sum(axis=1) / n[pick].sum(axis=1), [.025,.975]).tolist()


def comparisons(split, rows, stages, lock):
    pairs = [tuple(p) for p in lock['paired']]
    if split not in EXTERNAL:
        pairs += [('P90_Trace', 'P90_halfEdge'), ('P90_Trace', 'NoF'), ('P90_Trace', 'P90_Aligned'),
                  ('P90_Exact', 'P90_Swap'), ('P90_Exact', 'P90_Shift'), ('P90_Exact', 'P90_Relax'),
                  ('P90_Exact', 'P90_NoTerms'), ('Exact', 'Swap'), ('Exact', 'Shift'), ('Exact', 'Relax'),
                  ('Trace', 'HalfEdge'), ('P90', 'B0'), ('Edge', 'B0'), ('BandTrace', 'B0')]
    out = {}
    for stage in stages:
        for name, ref in pairs:
            if stage not in rows[0][name] or stage not in rows[0][ref]:
                continue
            result = contrast(rows, ref, name, stage, CFG)
            clustered(result)
            out[f'{name}-{ref}-{stage}'] = result
    return out


def evaluate(family):
    lock = protocol()
    external = family.startswith('external')
    stages = ('ABC',) if family.endswith('_c') else ('B','AB')
    splits = list(EXTERNAL) if external else (['validation'] if len(stages) == 1 else ['train', 'validation'])
    reports = {}
    for split in splits:
        names, rows, costs = load_rows(split, lock, stages == ('ABC',))
        role = role_report(names, rows, stages)
        paired = comparisons(split, rows, stages, lock)
        reports[split] = dict(n=len(rows), roles=role, paired=paired, costs=costs)
        print(split, len(rows), role['targets'], flush=True)
    # The 12 primary external AB tests form one family. Secondary B, ABC are separate.
    for stage in stages:
        tests = [v for report in reports.values() for k,v in report['paired'].items() if k.endswith('-'+stage)]
        if external and stage == 'AB':
            check(len(tests) == 12, 'Missing primary comparison')
        holm(tests)
        for name, report in reports.items():
            for k,v in report['paired'].items():
                if k.endswith('-'+stage):
                    print(name,k,'Δ %+.6f, pH %.4g'%(v['delta'],v['p_holm']),flush=True)
    save(DEST/(family+'.json'), dict(lock=LOCK_ID, reports=reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('families',nargs='+',choices=('development','development_c','external','external_c'))
    for family in parser.parse_args().families:
        evaluate(family)
