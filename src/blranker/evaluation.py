"""SWE file-ranking metrics for runtime prediction records."""
from statistics import mean


def ranking_metrics(ranking, gold, cutoff=10):
    gold = list(dict.fromkeys(gold))
    if not gold:
        raise ValueError('Gold file list cannot be empty')
    ranking = list(ranking[:cutoff])
    labels = set(gold)
    hits = 0
    precision_sum = 0.0
    reciprocal = 0.0
    for rank, path in enumerate(ranking, 1):
        if path in labels:
            hits += 1
            precision_sum += hits / rank
            reciprocal = reciprocal or 1.0 / rank
    return {
        'MAP@10': precision_sum / len(labels),
        'MRR@10': reciprocal,
        'Top1': int(bool(ranking) and ranking[0] in labels),
        'Top5': int(any(path in labels for path in ranking[:5])),
        'Top10': int(any(path in labels for path in ranking[:10])),
        'Recall@10': hits / len(labels),
    }


def evaluate_predictions(predictions, manifest, split, cutoff=10):
    expected = manifest.get('samples', {}).get(split)
    if not isinstance(expected, list):
        raise ValueError(f'Unknown split {split}')
    by_row = {record.get('dataset_row'): record for record in predictions}
    if len(by_row) != len(predictions):
        raise ValueError('Predictions contain duplicate dataset rows')
    expected_ids = {row['dataset_row'] for row in expected}
    if set(by_row) != expected_ids:
        raise ValueError('Predictions do not cover the requested split')
    scores = []
    failed = 0
    for row in expected:
        prediction = by_row[row['dataset_row']]
        status = prediction.get('status')
        ranking = prediction.get('ranking')
        if status not in ('ok', 'failed') or not isinstance(ranking, list):
            raise ValueError(f'Invalid prediction at dataset row {row["dataset_row"]}')
        if status == 'failed':
            if ranking:
                raise ValueError('Failed predictions must have an empty ranking')
            failed += 1
            scores.append({key: 0 for key in ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')})
        else:
            scores.append(ranking_metrics(ranking, row['gold'], cutoff))
    fields = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')
    return {
        'split': split,
        'reports': len(scores),
        'successful': len(scores) - failed,
        'failed': failed,
        'denominator': 'all_reports_in_split',
        'metrics': {field: mean(score[field] for score in scores) for field in fields},
    }
