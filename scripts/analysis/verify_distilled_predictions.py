"""Recompute the registered BLRanker results from saved scores on CPU."""
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.bm25 import ranking_metrics
from run_frozen_distilled_baseline import aggregate_max, fuse, read_json, require

FIELDS = {'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10', 'MAP@10': 'average_precision_at_k',
          'MRR@10': 'reciprocal_rank_at_k', 'Recall@10': 'recall_at_k'}
IDENTITY = ('id', 'dataset_row', 'position', 'repository', 'issue_id', 'before_fix_sha', 'gold', 'status')


def check_metrics(actual, recorded, label):
    for key, value in actual.items():
        require(isclose(value, recorded[key], abs_tol=1e-12, rel_tol=0), f'{label}: {key} differs')


def verify_case(entry, case, source):
    label = entry['id']
    for record in (case, source):
        require(all(record[k] == entry[k] for k in IDENTITY), f'{label}: identity mismatch')
    order, maximum = aggregate_max(list(source['prior']), source['chunk_scores'])
    require(bool(order) == (entry['status'] == 'ok'), f'{label}: status and scores disagree')
    require(case['prior'] == source['prior'] and case['max_scores'] == maximum,
            f'{label}: inconsistent prior or Max scores')
    joint = {item['file_path']: item['score'] for item in case['joint_scores']}
    require(len(joint) == len(case['joint_scores']), f'{label}: duplicate joint scores')
    rankings = {'Max': order, 'C': fuse(order, maximum, joint, case['prior'])}
    require(rankings == case['orders'], f'{label}: ranking mismatch')
    metrics = {}
    for stage, paths in rankings.items():
        values = ranking_metrics(paths, entry['gold'], 10)
        metrics[stage] = {key: values[field] for key, field in FIELDS.items()}
        check_metrics(metrics[stage], case['metrics'][stage], f'{label} {stage}')
    return metrics


def verify_splits(splits, counts):
    seen_groups = set()
    seen_rows = set()
    for split, expected in counts.items():
        entries = splits[split]
        groups = {row['group_id'] for row in entries}
        rows = {row['dataset_row'] for row in entries}
        require(len(entries) == len(rows) == expected, f'{split}: unexpected sample count')
        require(not seen_groups.intersection(groups) and not seen_rows.intersection(rows),
                f'{split}: group or report overlaps another split')
        seen_groups.update(groups)
        seen_rows.update(rows)


def verify_predictions(bundle, definition):
    splits = {name: read_json(bundle / 'splits' / f'{name}.json') for name in definition['split_counts']}
    verify_splits(splits, definition['split_counts'])
    models = read_json(bundle / 'comparison.json')['models']
    fingerprints = read_json(bundle / 'archive_validation.json')['model_fingerprints']
    expected = {(model, split) for model in fingerprints for split in splits}
    tests = defaultdict(list)
    count = 0
    for group in read_json(bundle / 'predictions/index.json'):
        variant, seed, split = group['variant'], group['seed'], group['split']
        model = variant if seed is None else f'{variant}/seed{seed}'
        require((model, split) in expected and fingerprints[model] == group['student_sha256'],
                f'{model} {split}: unexpected group or model')
        expected.remove((model, split))
        entries = splits[split]
        require(group['reports'] == len(entries) == models[model][split]['reports'], 'Wrong group size')
        source_model = f'max_only/seed{seed}' if variant == 'full_distilled' else model
        require(group['directory'] == f'predictions/{model}/{split}' and
                group['chunk_scores_source'] == f'predictions/{source_model}/{split}', 'Wrong prediction source')
        scores = []
        for entry in entries:
            name = f"cases/{entry['position']:04d}.json"
            case = read_json(bundle / group['directory'] / name)
            source = case
            if variant == 'full_distilled':
                require(case['fixed_max_seed'] == seed and
                        case['fixed_max_student_sha256'] == fingerprints[source_model], 'Unpaired Max student')
                source = read_json(bundle / group['chunk_scores_source'] / name)
            scores.append(verify_case(entry, case, source))
        count += len(scores)
        for stage in ('Max', 'C'):
            summary = {k: mean(row[stage][k] for row in scores) for k in FIELDS}
            check_metrics(summary, models[model][split]['methods'][stage], f'{model} {split} {stage}')
            if split == 'test' and stage == 'C':
                tests[variant].append(summary)
    require(not expected and count == definition['model_report_predictions'], 'Incomplete prediction groups')
    averages = {}
    for variant, registered in definition['test_metrics'].items():
        averages[variant] = {k: mean(row[k] for row in tests[variant]) for k in FIELDS}
        check_metrics(averages[variant], registered, variant)
    return {'predictions': count, 'splits': definition['split_counts'], 'test': averages}


if __name__ == '__main__':
    # Check the complete manifest, model files and inference contract before reading scores.
    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/experiments/run_current_reranking.py'),
                    '--check-only'], check=True)
    current = read_json(ROOT / 'configs/baselines/current_reranking.json')
    definition = read_json(ROOT / current['definition'])
    print(json.dumps(verify_predictions(ROOT / definition['bundle'], definition), indent=2))
