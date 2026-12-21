"""Deterministic small-batch BM25 evaluation with explicit failure denominators."""

import csv
import json


def select_samples(rows, repositories, limit):
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('Small-batch limit must be an integer between 1 and 50')
    if not isinstance(repositories, list) or not repositories or any(not isinstance(r, str) or not r for r in repositories):
        raise ValueError('repositories must be a non-empty list of repository names')
    selected, seen = [], set()
    for dataset_row, row in enumerate(rows):
        if row['repo_name'] not in repositories:
            continue
        key = (row['repo_name'], row['issue_id'])
        if key in seen:
            raise ValueError('Duplicate repository/issue in the selected samples: ' + str(key))
        seen.add(key)
        selected.append({'dataset_row': dataset_row, 'report': row})
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError('No samples match the requested repositories')
    return selected


def mean_metrics(records, denominator, cutoff):
    fields = {'MAP@' + str(cutoff): 'average_precision_at_k',
              'MRR@' + str(cutoff): 'reciprocal_rank_at_k',
              'Top-1': 'top_1', 'Top-5': 'top_5', 'Top-10': 'top_10',
              'MeanRecall@' + str(cutoff): 'recall_at_k'}
    if not denominator:
        return None
    return {name: sum(record['metrics'][field] for record in records) / denominator
            for name, field in fields.items()}


def aggregate_results(records, cutoff, selected_count=None):
    if cutoff < 10:
        raise ValueError('Batch Top-10 reporting requires top_k >= 10')
    selected_count = len(records) if selected_count is None else selected_count
    if selected_count < len(records) or selected_count < 1:
        raise ValueError('Selected sample count must be positive and cover all attempted samples')
    if any(record['status'] not in ('ok', 'failed') for record in records):
        raise ValueError('Every attempted sample must be ok or failed')
    successes = [record for record in records if record['status'] == 'ok']
    if any(record['metrics']['k'] != cutoff for record in successes):
        raise ValueError('Cannot aggregate different ranking cutoffs')
    pending = selected_count - len(records)
    total_gold = sum(record['metrics']['gold_files'] for record in successes)
    missing_gold = sum(len(record['missing_gold']) for record in successes)
    return {
        'status': 'running' if pending else 'completed', 'cutoff': cutoff,
        'selected_samples': selected_count, 'attempted_samples': len(records),
        'successful_samples': len(successes), 'failed_samples': len(records) - len(successes),
        'pending_samples': pending,
        'failure_policy': 'Failed attempts contribute zero to primary metrics; successful-only metrics are also reported',
        'metrics': None if pending else mean_metrics(successes, selected_count, cutoff),
        'metrics_successful_only': mean_metrics(successes, len(successes), cutoff),
        'coverage': {'complete_samples': sum(not record['missing_gold'] for record in successes),
                     'incomplete_samples': sum(bool(record['missing_gold']) for record in successes),
                     'not_evaluated_samples': selected_count - len(successes),
                     'gold_files_in_successful_samples': total_gold, 'missing_gold_files': missing_gold,
                     'candidate_coverage': (total_gold - missing_gold) / total_gold if total_gold else None},
        'failures': [{'repository': record['repository'], 'issue_id': record['issue_id'],
                      'error_type': record['error_type'], 'error': record['error']} for record in records if record['status'] == 'failed'],
    }


def write_json(path, value):
    # A terminated run leaves the previous complete checkpoint intact.
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_checkpoints(folder, records, summary):
    write_json(folder / 'samples.json', records)
    write_json(folder / 'summary.json', summary)
    fields = ['position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status',
              'indexed_files', 'gold_files', 'missing_gold_files', 'K', 'AP@K', 'RR@K', 'Top-1', 'Top-5', 'Top-10',
              'Recall@K', 'query_truncated', 'elapsed_seconds', 'result_file', 'error_type', 'error']
    with (folder / 'samples.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            metrics = record.get('metrics') or {}
            writer.writerow({**{field: record.get(field, '') for field in fields},
                             'gold_files': metrics.get('gold_files', ''),
                             'K': metrics.get('k', ''),
                             'missing_gold_files': len(record['missing_gold']) if record['status'] == 'ok' else '',
                             'AP@K': metrics.get('average_precision_at_k', ''),
                             'RR@K': metrics.get('reciprocal_rank_at_k', ''),
                             'Top-1': metrics.get('top_1', ''), 'Top-5': metrics.get('top_5', ''),
                             'Top-10': metrics.get('top_10', ''), 'Recall@K': metrics.get('recall_at_k', '')})
    with (folder / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        values = {field: summary[field] for field in ('status', 'selected_samples', 'successful_samples', 'failed_samples', 'pending_samples')}
        values.update(summary['metrics'] or {})
        writer = csv.DictWriter(handle, fieldnames=list(values))
        writer.writeheader()
        writer.writerow(values)
    print(json.dumps({field: summary[field] for field in ('selected_samples', 'successful_samples', 'failed_samples', 'metrics', 'coverage')}, ensure_ascii=False, indent=2), flush=True)
    print('Batch results:', folder, flush=True)
    return folder, summary
