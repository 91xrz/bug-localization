"""Validation only. Analyze how much ABC change is observable with identical Max heads and logits."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from rghr_rerank import OUT, OUTPUT, SEEDS, digest, read, require, seal, sealed, sha
from bug_localization.paired_statistics import inference

METHODS = {'B0': 'frozen', 'R_path@0.5': 'roles2', 'NoF': 'controlled1', 'P90': 'controlled1'}


def verified(method, selection):
    folder = OUTPUT / METHODS[method] / method / 'validation'
    summary, audit = sealed(folder / 'summary.json'), sealed(folder / 'audit.json')
    require(audit['status'] == 'passed' and audit['summary_sha256'] == sha(folder / 'summary.json')
            and summary['reports'] == len(selection) and summary['failed'] == 0, 'Require audited complete validation')
    rows = [sealed(folder / 'cases' / f"{m['position']:04d}.json") for m in selection]
    require(digest([digest(r) for r in rows]) == summary['case_set_sha256'], 'Invalid case set')
    if method != 'B0':
        prefetch = sealed(folder / 'prefetch.json')
        lookup = {r['position']: r for r in prefetch['cases']}
        require(len(lookup) == len(rows) and all(lookup[r['position']]['input_sha256'] == r['input_sha256']
                and lookup[r['position']]['upstream_sha256'] == r['lineage']['upstream_sha256'] for r in rows),
                'Prefetched and scored evidence differ')
    return rows


def scores(seed):
    result = {}
    for row in seed['chunk_scores']:
        path = row['file_path']
        result[path] = max(result.get(path, float('-inf')), row['score'])
    joint = {row['file_path']: row['score'] for row in seed['joint_scores']}
    return [(p, result[p], joint[p]) for p in seed['Max'][:10]]


def analyze(before, after, projects):
    counts = Counter()
    effects = Counter()
    deltas = []
    for a, b in zip(before, after, strict=True):
        require(a['position'] == b['position'], 'Order drift')
        deltas.append(b['metrics']['MAP@10'] - a['metrics']['MAP@10'])
        counts['changed_ab_sets'] += set(a['AB']) != set(b['AB'])
        for seed in map(str, SEEDS):
            x, y = a['seeds'][seed], b['seeds'][seed]
            if set(x['Max'][:10]) != set(y['Max'][:10]):
                category = 'head_set_changed'
            elif x['Max'][:10] != y['Max'][:10]:
                category = 'head_order_changed'
            elif scores(x) != scores(y):
                category = 'head_logits_changed'
            else:
                category = 'fixed_head_and_logits'
                if all(a['prior'][p] == b['prior'][p] for p in x['Max'][:10]):
                    require(x['ABC'][:10] == y['ABC'][:10], 'Unexplained reranking')
            delta = y['metrics']['MAP@10'] - x['metrics']['MAP@10']
            counts[category] += 1
            counts[category + '_changed_ap'] += abs(delta) > 1e-12
            effects[category] += delta / (len(before) * 2)
    stats = inference(deltas, projects, seed=20261215, repetitions=20000)
    require(abs(sum(effects.values()) - stats['delta']) < 1e-12, 'Delta decomposition mismatch')
    stats['report_and_seed_counts'] = dict(counts)
    stats['contribution_to_map'] = dict(effects)
    stats['removed_one_max_gain'] = (sum(deltas)-max(deltas))/(len(deltas)-1)
    return stats


def run():
    meta = read(OUT / 'validation.json')
    require(len(meta) == 400, 'Require all 400 validation reports')
    data = {k: verified(k, meta) for k in METHODS}
    projects = [r['repository'] for r in meta]
    tests = {f'{b} minus {a}': analyze(data[a], data[b], projects) for a, b in combinations(data, 2)}
    ordered = sorted(tests.values(), key=lambda v: v['p_two_sided_paired_randomization'])
    previous = 0.
    for i, stats in enumerate(ordered):
        previous = min(1., max(previous, (len(tests)-i)*stats['p_two_sided_paired_randomization']))
        stats['holm_six_abc_contrasts'] = previous
    result = {'selection': sha(OUT / 'validation.json'), 'methods': METHODS, 'scope': 'exploratory',
              'comparisons': tests}
    seal(OUTPUT / 'validation_contrasts.json', result)
    for name, stats in tests.items():
        print(name, *[stats[k] for k in ('delta', 'ci95_project_stratified_bootstrap', 'holm_six_abc_contrasts',
                                        'wins', 'ties', 'losses', 'macro_project_delta', 'removed_one_max_gain')],
              stats['contribution_to_map'])


if __name__ == '__main__':
    run()
