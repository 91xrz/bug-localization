"""Post-hoc fit/transfer diagnosis of an existing student; no weight updates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import encoded, predict, read, save, verify, rank_head
from evaluate_head_distillation import model_for
from bug_localization.bm25 import ranking_metrics
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_astra_v1'


def comparison(row, scores, weight):
    gold = set(row['gold'])
    eligible = 0 < sum(p in gold for p in row['head']) < len(row['head'])
    orders = {'baseline': row['head']+row['tail'] if row['upstream_ok'] else [],
              'teacher': row.get('teacher_order', []) if row['teacher_ok'] else []}
    for name, w in [('student_only', 1.), ('deployed_fusion', weight)]:
        orders[name] = rank_head(row['head'], scores, row['baseline_scores'], w)+row['tail'] if scores else []
    metrics = {name: ranking_metrics(order, row['gold'], 10) for name, order in orders.items()}
    agreement = {}
    if row['teacher_ok'] and row['head']:
        teacher = orders['teacher'][:len(row['head'])]
        for name in ('student_only', 'deployed_fusion'):
            ranks = {p: i for i, p in enumerate(orders[name][:len(teacher)])}
            pairs = [(teacher[i], teacher[j]) for i in range(len(teacher)) for j in range(i+1, len(teacher))]
            agreement[name] = {'teacher_first_path': int(orders[name][0] == teacher[0]),
                               'teacher_pair_agreement': statistics.fmean(ranks[a] < ranks[b] for a, b in pairs)}
    return {'id': row['id'], 'position': row['position'], 'repository': row['repository'], 'eligible_train_loss': eligible,
            'teacher_valid': row['teacher_ok'], 'scores': scores, 'metrics': metrics, 'agreement': agreement,
            'orders': orders}


def summarize(rows):
    result = {}
    for group, subset in [('all_reports', rows), ('eligible_train_loss', [r for r in rows if r['eligible_train_loss']])]:
        result[group] = {'n': len(subset), 'methods': {name: {
            'MAP@10': statistics.fmean(r['metrics'][name]['average_precision_at_k'] for r in subset),
            'Top1': statistics.fmean(r['metrics'][name]['top_1'] for r in subset)}
            for name in ('baseline', 'teacher', 'student_only', 'deployed_fusion')}}
        valid = [r for r in subset if r['teacher_valid']]
        result[group]['teacher_agreement'] = {name: {key: statistics.fmean(r['agreement'][name][key] for r in valid)
            for key in ('teacher_first_path', 'teacher_pair_agreement')} for name in ('student_only', 'deployed_fusion')}
    return result


def main(out, destination, device):
    import torch
    verify(out)
    destination.mkdir(parents=True, exist_ok=False)
    selection = read(out / 'selection_locked.json')['selected']
    rr = model_for(out, selection, device, merged=False)
    train_rows = read(out / 'data/train.json')
    groups = encoded(rr, train_rows, selection['input_tokens'])
    start = time.monotonic()
    scored = []
    for i, group in enumerate(groups, 1):
        row = group['row']
        values = predict(rr, group, selection['microbatch_tokens']) if row['upstream_ok'] else []
        scored.append(comparison(row, values, selection['weight']))
        if i % 50 == 0:
            print('training-fit diagnostic', i, '/333', flush=True)
    save(destination / 'train_predictions.json', scored)
    # Reuse the exact selected development predictions rather than scoring again.
    validation = read(out / 'data/validation.json')
    validation_result = read(Path(selection['validation_file']))
    if sha256_file(Path(selection['validation_file'])) != selection['validation_sha256']:
        raise ValueError('Development checkpoint changed')
    val = []
    for row, result in zip(validation, validation_result['records'], strict=True):
        if row['id'] != result['id']:
            raise ValueError('Development alignment mismatch')
        val.append(comparison(row, result['scores'], selection['weight']))
    save(destination / 'validation_comparison.json', val)
    q_truncated = {g['row']['id'] for g in groups if any(m['query_truncated'] for m in g['lengths'])}
    summary = {'purpose': 'Diagnostic only: evaluate already-trained weights on training reports; no training or selection change.',
        'train': summarize(scored), 'validation': summarize(val),
        'train_query_truncated_reports': len(q_truncated),
        'train_code_truncated_file_inputs': sum(m['document_truncated'] for g in groups for m in g['lengths']),
        'trainable_parameters': read(out / 'trials' / selection['trial'] / 'summary.json')['trainable_parameters'],
        'base_parameter_count_with_adapter': sum(p.numel() for p in rr.model.parameters()),
        'elapsed_seconds': time.monotonic()-start, 'selection_sha256': sha256_file(out / 'selection_locked.json'),
        'program_sha256': sha256_file(Path(__file__))}
    save(destination / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--destination', type=Path, default=OUT / 'diagnostics/capacity_20261128')
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    main(args.output.resolve(), args.destination.resolve(), args.device)
