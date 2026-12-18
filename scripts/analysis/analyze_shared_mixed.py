"""Replay locked predictions and compare paired, two-seed report scores."""
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'scripts/analysis'), str(ROOT / 'src')]
from analyze_shared_lora import holm, table
from bug_localization.paired_statistics import inference
from bug_localization.swe_protocol import FIELDS, score_ranking
from evaluate_shared_lora import predict
from train_shared_mixed import ARMS, CFG, OUT, SEEDS, checked, read, require, save, sha

PRIMARY = 'MAP@10'
HEAD = ('Top10', 'Recall@10')
ID = ('position', 'dataset_row', 'repository', 'issue_id', 'status')


def score_views(row, record, prior):
    """Keep the Max head and tail fixed. The secondary rule never drives selection."""
    order, z, u = record['order'], record['z'], record['u']
    beta, weight = CFG['secondary_fusion']
    head = sorted(order[:10], key=lambda f: -((1 - beta)*z[f] + beta*u[f] + weight*prior[f]))
    views = {}
    for name, ranking in [('primary', record['ranking']), ('max', order), ('secondary', head + order[10:])]:
        views[name] = score_ranking(record['status'], ranking, row['gold'])
        require(all(views[name][k] == views['primary'][k] for k in HEAD), 'Changed retrieval head')
    return views


def compare(samples, seeds, contrasts, stats):
    """Average paired differences within each report before inference, preserving project sizes."""
    comparisons = {}
    for a, b in contrasts:
        by_seed = [[s[f'{a}_{seed}_{PRIMARY}'] - s[f'{b}_{seed}_{PRIMARY}'] for s in samples]
                   for seed in seeds]
        delta = [mean(row) for row in zip(*by_seed, strict=True)]
        report = inference(delta, [s['repository'] for s in samples], seed=stats['seed'],
                           repetitions=stats['repetitions'])
        report['per_seed'] = {str(k): mean(d) for k, d in zip(seeds, by_seed, strict=True)}
        comparisons[f'{a}-{b}'] = report
    holm(list(comparisons.values()))
    return comparisons


def paired_rows(comparisons):
    return [dict(contrast=name, n=stats['n'], **{f'delta_{k}': v for k, v in stats['per_seed'].items()},
                 delta=stats['delta'], lo=stats['ci95_project_stratified_bootstrap'][0],
                 hi=stats['ci95_project_stratified_bootstrap'][1],
                 p=stats['p_two_sided_paired_randomization'], holm=stats['p_holm'],
                 wins=stats['wins'], ties=stats['ties'], losses=stats['losses'])
            for name, stats in comparisons.items()]


def report(split, rows, runs):
    """Use only the predictions passed by the development or locked-test runner."""
    require(len(rows) == {'validation': 400, 'test': 1294}[split]
            and set(runs) == {(a, s) for a in ARMS for s in SEEDS}, 'Incomplete paired comparison')
    cases = [{k: row[k] for k in ID} for row in rows]
    priors = [checked(ROOT / r['input_file'], r['input_sha256'])['prior'] for r in rows]
    scores, summaries = [], {}
    for arm in ARMS:
        pooled = {v: [] for v in ('primary', 'max', 'secondary')}
        for seed in SEEDS:
            path, identity = runs[arm, seed]
            summary = read(path / 'summary.json')
            require(identity == summary['identity'] and summary['split'] == split
                    and len(summary['checksums']) == len(rows), 'Unpaired summary')
            summaries[f'{arm}_{seed}'] = sha(path / 'summary.json')
            views = []
            for data, case, prior in zip(predict(path, rows, identity), cases, priors, strict=True):
                row, rec, checksum = data
                require(summary['checksums'][str(row['position'])] == checksum, 'Changed raw scores')
                values = score_views(row, rec, prior)
                views.append(values)
                case.update({f'{arm}_{seed}_{metric}': v for metric, v in values['primary'].items()})
                for name in ('max', 'secondary'):
                    case[f'{arm}_{seed}_{name}_MAP@10'] = values[name][PRIMARY]
            for name, per_seed in pooled.items():
                metrics = {key: mean(v[name][key] for v in views) for key in FIELDS}
                if name == 'primary':
                    require(metrics == summary['metrics'], 'Summary and replay disagree')
                per_seed.append(metrics)
                scores.append(dict(arm=arm, seed=seed, view=name, **metrics))
        for name, per_seed in pooled.items():
            averages = {key: mean(m[key] for m in per_seed) for key in FIELDS}
            scores.append(dict(arm=arm, seed='mean', view=name, **averages))
    comparisons = compare(cases, SEEDS, CFG['contrasts'], CFG['statistics'])
    dest = OUT / 'analysis' / split
    result = dict(split=split, reports=len(rows), failed=sum(r['status'] == 'failed' for r in rows),
                  predictions=len(rows)*len(runs), summaries=summaries, scores=scores, comparisons=comparisons)
    save(dest / 'comparison.json', result)
    table(dest / 'scores.csv', scores)
    table(dest / 'cases.csv', cases)
    table(dest / 'paired.csv', paired_rows(comparisons))
    for row in scores:
        if row['view'] == 'primary' and row['seed'] == 'mean':
            print(split, row, flush=True)
    return result
