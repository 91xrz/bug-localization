"""Independently report B retrieval and AB initialization for generator swaps.

Uses the same frozen train600/validation400/test1294 split as distilled C.
No generation, retrieval, scoring, or writes to historical results occur here.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import evaluate_b_generator_swap as raw
import evaluate_b_generator_distilled as distilled

STAGES = ('B', 'AB')
METRICS = raw.METRICS
require, read, checked, save, sha = raw.require, raw.read, raw.checked, raw.save, raw.sha256_file


def outcome(sample, status, gold, rankings, error=None):
    require(status in ('ok', 'failed') and set(rankings) == set(STAGES), 'Invalid retrieval outcome')
    require(all((0 < len(v) <= 50) if status == 'ok' else not v for v in rankings.values()),
            'Successful ranking missing or failed ranking nonempty')
    return {**sample, 'status': status, 'gold': gold, 'rankings': rankings,
            'metrics': {name: raw.independent_metrics(order, gold) for name, order in rankings.items()}, 'error': error}


def means(records, stage):
    return {key: sum(r['metrics'][stage][key] for r in records) / len(records) for key in METRICS} if records else None


def summarize(records, expected):
    allowed = {r['position'] for r in expected}
    require(len(records) == len({r['position'] for r in records}) and {r['position'] for r in records} <= allowed
            and all(r['status'] in ('ok', 'failed') for r in records), 'Duplicate, unexpected, or pending outcomes cannot count as completed')
    successful = [r for r in records if r['status'] == 'ok']
    failed = [r for r in records if r['status'] == 'failed']
    pending = len(expected) - len(records)
    return {'status': 'partial' if pending else 'completed', 'selected_samples': len(expected),
            'attempted_samples': len(records), 'successful_samples': len(successful), 'excluded_failed_samples': len(failed),
            'pending_samples': pending, 'denominator': len(successful),
            'metrics': {stage: means(successful, stage) for stage in STAGES},
            'successful_positions': sorted(r['position'] for r in successful),
            'excluded_failures': [{key: r.get(key) for key in (*raw.IDENTITY, 'error')} for r in failed],
            'failure_reasons': dict(Counter(r.get('error') or 'Original generation failure' for r in failed))}


def paired(records, reference, positions=None):
    a, b = ({r['position']: r for r in rows if r['status'] == 'ok'} for rows in (records, reference))
    common = sorted(a.keys() & b.keys() & (set(positions) if positions is not None else a.keys()))
    result = {'denominator': len(common), 'positions': common, 'methods': {}}
    for stage in STAGES:
        left, right = means([a[p] for p in common], stage), means([b[p] for p in common], stage)
        delta = [a[p]['metrics'][stage]['MAP@10'] - b[p]['metrics'][stage]['MAP@10'] for p in common]
        result['methods'][stage] = {'arm': left, 'reference': right,
            'delta': {metric: left[metric] - right[metric] for metric in METRICS} if common else None,
            'AP_wins': sum(d > 1e-12 for d in delta), 'AP_ties': sum(abs(d) <= 1e-12 for d in delta),
            'AP_losses': sum(d < -1e-12 for d in delta)}
    return result


def load_reference(ctx, sample):
    root = ctx['output']
    path = root / 'reference/cases' / f"{sample['position']:04d}.json"
    if not path.exists():
        return None
    row = checked(path)
    raw.assert_identity(row, sample)
    gold = ctx['rows'][sample['position']]['gold']
    require(row['gold'] == gold and row['reference_protocol_sha256'] == sha(root / 'reference/protocol.json'),
            'Reference labels/protocol changed')
    value = outcome(sample, row['status'], gold, {stage: row['rankings'][stage] for stage in STAGES},
                    row.get('error') or row['generation_audit'].get('original_failure'))
    require(all(value['metrics'][stage] == row['metrics_by_method'][stage] for stage in STAGES),
            'Reference B/AB metrics changed')
    return value


def load_arm(ctx, arm, sample, context):
    folder = ctx['output'] / arm
    position = sample['position']
    path = folder / 'prepared' / f'{position:04d}.json'
    if not path.exists():
        return None
    require(context is not None, 'Prepared retrieval has no frozen downstream protocol')
    prepared = checked(path)
    raw.assert_identity(prepared, sample)
    gold = ctx['rows'][position]['gold']
    generation = raw.audit_new_generation(folder / 'generation' / f'{position:04d}.json', sample,
        ctx['data'][sample['dataset_row']]['body'], context)
    require(prepared['status'] == generation['status'], 'Retrieval created a synthetic failure')
    raw.verify_new_preparation(folder, prepared, generation, sample, gold, context)
    rankings = {stage: [] for stage in STAGES}
    if prepared['status'] == 'ok':
        rankings = {'B': [r['file_path'] for r in prepared['b_ranking'][:50]], 'AB': prepared['ab_order']}
    return outcome(sample, prepared['status'], gold, rankings, generation.get('generation_error'))


def evaluate(ctx, positions=None):
    samples = raw.requested_samples(ctx['selection'], positions)
    arms = list(ctx['config']['arms'])
    contexts = {arm: raw.arm_context(ctx['output'] / arm, ctx['source_config'], ctx['selection']) for arm in arms}
    models = {'qwen3_reference': []} | {arm: [] for arm in arms}
    for sample in samples:
        reference = load_reference(ctx, sample)
        if reference is not None:
            models['qwen3_reference'].append(reference)
        for arm in arms:
            value = load_arm(ctx, arm, sample, contexts[arm])
            if value is not None:
                models[arm].append(value)
    cohorts = {'all2294': samples, **{label: [s for s in samples if ctx['rows'][s['position']]['split'] == split]
        for label, split in [('train600', 'train'), ('validation400', 'validation'), ('test1294', 'test')]}}
    report = {'status': 'partial', 'is_final': False, 'scope': 'smoke' if positions else 'full',
              'selected_samples': len(samples), 'requested_positions': [s['position'] for s in samples],
              'selection_sha256': ctx['selection']['selection_sha256'],
              'split_bundle_manifest_sha256': ctx['config']['manifest_sha256'], 'primary_partition': 'test1294',
              'stages': list(STAGES), 'seed_policy': 'B/AB are upstream of C and do not vary with distilled seed',
              'failure_policy': 'Exclude execution failures; retain valid misses; pending is neither failure nor completed',
              'partition_policy': 'Test1294 primary; train600/validation400/all2294 descriptive only',
              'cohorts': {}}
    for label, members in cohorts.items():
        allowed = {s['position'] for s in members}
        rows = {model: [r for r in values if r['position'] in allowed] for model, values in models.items()}
        common = set.intersection(*({r['position'] for r in values if r['status'] == 'ok'} for values in rows.values()))
        report['cohorts'][label] = {'models': {model: summarize(values, members) for model, values in rows.items()},
            'paired_vs_qwen3': {arm: paired(rows[arm], rows['qwen3_reference']) for arm in arms},
            'common_success': {'denominator': len(common), 'positions': sorted(common),
                'models': {model: {stage: means([r for r in values if r['position'] in common], stage) for stage in STAGES}
                           for model, values in rows.items()},
                'paired_vs_qwen3': {arm: paired(rows[arm], rows['qwen3_reference'], common) for arm in arms}}}
    complete = all(s['pending_samples'] == 0 for s in report['cohorts']['all2294']['models'].values())
    report.update(status='completed' if complete else 'partial', is_final=complete and positions is None,
                  updated_at=datetime.now(timezone.utc).isoformat(), implementation_sha256=sha(Path(__file__)))
    destination = ctx['output'] / ('evaluation_retrieval_smoke' if positions else 'evaluation_retrieval')
    save(destination / 'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_distilled_20261204.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--positions', help='Comma-separated full positions, or smoke')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate existing retrieval inputs (the only operation)')
    args = parser.parse_args()
    ctx = distilled.context(ROOT / args.config, args.output)
    positions = ([s['position'] for s in read(ctx['output'] / 'smoke_selection.json')['samples']] if args.positions == 'smoke'
                 else [int(p) for p in args.positions.split(',')] if args.positions else None)
    result = evaluate(ctx, positions)
    print(json.dumps({k: result[k] for k in ('status', 'scope', 'is_final', 'selected_samples')}), flush=True)
