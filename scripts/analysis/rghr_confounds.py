"""Post-hoc path-role sensitivity. Read sealed training and validation predictions only."""
from collections import Counter, defaultdict

import numpy as np

from rghr_statistics import (BUNDLE, DEST, IDENTITY, RUN, dump, holm, inference, measures,
                             ranking, read, require)
from bug_localization.rghr import test_role

GRAPH = 'G4f.3@0.5'
METHODS = [('graph1', GRAPH, 'B0'), ('graph1', GRAPH, 'G1_out10@0.25'),
           ('graph1', GRAPH, 'G4.3@0.5'), ('roles2', 'R_path@0.5', 'B0'),
           ('ground1', 'P90', 'B0')]


def observed(split):
    """A complete run per split is required. Only the training pilot has all graph arms."""
    meta = read(RUN / f'{split}.json')
    source = 'train' if split == 'pilot' else split
    labels = {m['position']:m for m in read(BUNDLE / f'splits/{source}.json')}
    require(len(meta) == {'train': 600, 'pilot': 96, 'validation': 400}[split], 'Wrong sample count')
    require(len({m['position'] for m in meta}) == len(meta), 'Duplicate samples')
    available = {run for run, _, _ in METHODS if all(
        (RUN / 'rankings' / run / f"{m['position']:04d}.json").is_file() for m in meta)}
    result = []
    for m in meta:
        n = m['position']
        label = labels[n]
        require(all(label[k] == m[k] for k in IDENTITY), 'Identity mismatch')
        methods = {}
        for run in sorted(available):
            record = ranking(RUN / 'rankings' / run / f'{n:04d}.json', m)
            require(record['status'] == 'ok', 'Unexpected missing train/validation prediction')
            if methods:
                require(methods['B0'] == record['methods']['B0'], 'Baseline mismatch across runs')
            for r, arm, ref in METHODS:
                if run == r:
                    for name in (arm, ref):
                        methods[name] = record['methods'][name]
        result.append((m, set(label['gold']), methods))
    return result, available


def test_in(order, k):
    return any(test_role(p) for p in order[:k])


def groups(b, ab):
    first_test = test_in(b, 1)
    return {'b_test_first': first_test, 'b_non_test_first': not first_test,
            'b_test_2_to_10_only': not first_test and test_in(b, 10),
            'no_test_b10': not test_in(b, 10), 'no_test_ab10': not test_in(ab, 10),
            'no_test_both10': not test_in(b, 10) and not test_in(ab, 10),
            'no_test_b50': not test_in(b, 50), 'no_test_both50': not test_in(b, 50) and not test_in(ab, 50)}


def summarize(values):
    if not values:
        return {'n': 0}
    a, b = np.array(values).T
    d = b-a
    return {'n':len(a), 'before':float(a.mean()), 'after':float(b.mean()), 'delta':float(d.mean()),
            'wins':int((d > 1e-12).sum()), 'ties':int((np.abs(d) <= 1e-12).sum()),
            'losses':int((d < -1e-12).sum())}


def run(split):
    rows, available = observed(split)
    counter, by_project = Counter(), defaultdict(Counter)
    for m, gold, methods in rows:
        for c in (counter, by_project[m['repository']]):
            c['reports'] += 1
            c['labels'] += len(gold)
            c['test_labels'] += sum(map(test_role, gold))
            for stage in ('B', 'AB'):
                ranking0 = methods['B0'][stage]
                for k in (1, 10, 50):
                    c[f'{stage}_test_at_{k}'] += int(test_in(ranking0, k))
                    c[f'{stage}_test_slots_{k}'] += sum(map(test_role, ranking0[:k]))
                    c[f'{stage}_slots_{k}'] += len(ranking0[:k])
    data = {'split': split, 'counts': counter, 'projects': by_project, 'comparisons': {}}
    tests, sensitivity = [], []
    for name, arm, baseline in METHODS:
        if name not in available:
            continue
        for stage in ('B', 'AB'):
            pairs = defaultdict(list)
            repos = []
            for m, gold, methods in rows:
                repos.append(m['repository'])
                order0, order1 = methods[baseline][stage], methods[arm][stage]
                require(len(order0) == len(order1) <= 50, 'Budget mismatch')
                for order in (order0, order1):
                    require(len(order) == len(set(order)), 'Duplicate candidates')
                pair = [measures(order, gold)[0] for order in (order0, order1)]
                pairs['full'].append(pair)
                # Stable common reordering, no additions/deletions. Not a deployable method.
                pairs['both_test_last'].append([measures(sorted(order, key=test_role), gold)[0]
                                                for order in (order0, order1)])
                for label, condition in groups(methods['B0']['B'], methods['B0']['AB']).items():
                    members = pairs[label]
                    if condition:
                        members.append(pair)
            key = f'{stage} {arm} vs {baseline}'
            data['comparisons'][key] = {k:summarize(v) for k,v in pairs.items()}
            for v, store in [('full', tests), ('both_test_last', sensitivity)]:
                block = data['comparisons'][key][v]
                before, after = np.array(pairs[v]).T
                d = after - before
                stats = inference(d, repos, seed=20261215, repetitions=20000)
                require(abs(stats['delta']-block['delta']) < 1e-12, 'Delta mismatch')
                block.update({k:stats[k] for k in ('ci95_project_stratified_bootstrap',
                                                    'p_two_sided_paired_randomization',
                                                    'macro_project_delta', 'leave_one_project_out')})
                store.append(block)
    holm(tests)
    holm(sensitivity)
    data['holm_family_per_condition'] = len(tests)
    scope = 'full' if len(available) == 3 else 'roles_only'
    dump(DEST / 'confounds' / f'{split}_{scope}.json', data)
    print(split, counter)
    for name, comparison in data['comparisons'].items():
        print(name, *(f"{g}={v['n']}:{v.get('delta', 0):+.5f}" for g,v in comparison.items()
                      if g in ('full','b_test_first','b_non_test_first','no_test_b10','no_test_both10','both_test_last')))


def controlled_summary(split):
    """Combine the six B/AB follow-up tests, independent of partial C scoring."""
    tests = {}
    for suffix in ('b47fd8f1ab87', 'bafb0d6e04d4'):
        original = read(DEST / 'controlled1' / f'{split}_{suffix}.json')
        require(original['split'] == split and original['run'] == 'controlled1', 'Wrong controlled split')
        for name, records in original['comparisons'].items():
            for stage in ('B', 'AB'):
                block = records[stage]
                require(block['n'] == {'train':600, 'validation':400}[split], 'Incomplete contrast')
                label = f"{stage} {name} vs {original['baseline']}"
                tests[label] = {k: block[k] for k in (
                    'n', 'delta', 'ci95_project_stratified_bootstrap', 'p_two_sided_paired_randomization',
                    'wins', 'ties', 'losses', 'macro_project_delta', 'delta_without_largest_gain', 'overall')}
    require(len(tests) == 6, 'Incorrect follow-up family')
    holm(list(tests.values()))
    dump(DEST / 'confounds' / f'{split}_controlled.json', tests)


if __name__ == '__main__':
    for split in ('validation', 'train', 'pilot'):
        run(split)
    for split in ('validation', 'train'):
        controlled_summary(split)
