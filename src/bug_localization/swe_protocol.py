"""Frozen SWE report membership and per-report evaluation shared by HyRER and controls."""
import hashlib
import json
from pathlib import Path
from statistics import mean

from .bm25 import ranking_metrics
from .max_margin_data import SPLITS, duplicate_groups


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path('configs/experiments/swe_protocol_v1.json')
CONFIG_SHA256 = '07bbb30f07a3faba9a2a42374ec8cb905c7bb365785f3cd53488496c432f3421'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')
FIELDS = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
          'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10', 'Recall@10': 'recall_at_k'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Frozen SWE file changed: {path}')
    return json.loads(raw)


def _check_identity(row, expected):
    for key in (*IDENTITY, 'query_sha256', 'labels_sha256'):
        if key not in IDENTITY and key not in row:
            continue
        if type(row.get(key)) is not type(expected[key]) or row[key] != expected[key]:
            raise ValueError(f"Wrong {key} for SWE dataset row {expected['dataset_row']}")


def score_ranking(status, ranking, gold):
    """Use all repair labels, including files missing from the candidate set."""
    if status not in ('ok', 'failed') or (status == 'failed' and ranking != []):
        raise ValueError('Expected a completed ranking or a failed method with an empty ranking')
    if not isinstance(ranking, list) or not all(isinstance(p, str) and p for p in ranking):
        raise ValueError('Expected a list of file paths')
    values = ranking_metrics(ranking, gold, 10)
    return {key: values[field] for key, field in FIELDS.items()}


def _sample_metrics(row, expected):
    """Accept raw rankings with verified labels, or audited batch samples.json metrics."""
    status = row.get('status')
    if status == 'failed' and row.get('metrics') is not None:
        raise ValueError('A failed method cannot supply metrics')
    if 'gold' in row and _digest(row['gold']) != expected['labels_sha256']:
        raise ValueError(f"Changed labels for SWE dataset row {expected['dataset_row']}")
    if 'ranking' in row:
        if 'gold' not in row:
            raise ValueError('Raw rankings require the original gold list at evaluation')
        return score_ranking(status, row['ranking'], row['gold'])
    metrics = row.get('metrics')
    if status == 'failed':
        return dict.fromkeys(FIELDS, 0)
    if status != 'ok' or not isinstance(metrics, dict) or metrics.get('k') != 10:
        raise ValueError('Expected audited @10 metrics or an explicit method failure')
    result = {}
    for key, field in FIELDS.items():
        value = metrics.get(field)
        if type(value) not in (int, float) or not 0 <= value <= 1 or (key.startswith('Top') and value not in (0, 1)):
            raise ValueError(f'Invalid {key} in SWE samples')
        result[key] = value
    rr = result['MRR@10']
    if (result['Top1'] != (rr == 1) or result['Top5'] != (rr >= 1 / 5)
            or result['Top10'] != (rr >= 1 / 10) or (0 < rr < 1 / 10)
            or bool(result['MAP@10']) != bool(rr) or bool(result['Recall@10']) != bool(rr)
            or result['MAP@10'] > result['Recall@10']):
        raise ValueError('Inconsistent per-report SWE metrics')
    return result


class SWEProtocol:
    """Pin split membership to global positions in the original SWE selection, without resampling."""

    def __init__(self, root=ROOT):
        self.root = root
        cfg = self.config = _checked(root / CONFIG, CONFIG_SHA256)
        full = _checked(root / cfg['selection'], cfg['selection_file_sha256'])
        self._samples = full['samples']
        self._metadata_sha = full['dataset_metadata_sha256']
        if _digest(self._samples) != full['selection_sha256'] or full['selection_sha256'] != cfg['selection_sha256']:
            raise ValueError('SWE selection fingerprint differs')
        self._positions = {s: tuple(positions) for s, positions in cfg['positions'].items()}
        self.counts = cfg['split_counts']
        if set(self._positions) != set(SPLITS) or self.counts != {s: len(self._positions[s]) for s in SPLITS}:
            raise ValueError('Incorrect SWE split counts')
        positions = [p for split in SPLITS for p in self._positions[split]]
        if sorted(positions) != list(range(1, len(self._samples) + 1)):
            raise ValueError('SWE splits must cover each report exactly once')
        owners = {}
        for split, group in self._positions.items():
            if group != tuple(sorted(group)):
                raise ValueError(f'Unordered {split} positions')
            for pos in group:
                row = self._samples[pos - 1]
                if (row['position'], row['dataset_row']) != (pos, pos - 1):
                    raise ValueError('SWE row numbering differs')
                for key in ((row['repository'], row['issue_id']), row['query_sha256']):
                    if owners.setdefault(key, split) != split:
                        raise ValueError('Duplicate issue or body crosses SWE splits')

    def reports(self, split):
        """Return global identities and query fingerprints only, safe for inference planning."""
        return [{k: row[k] for k in (*IDENTITY, 'query_sha256')}
                for row in self._rows(split)]

    def _rows(self, split):
        if split not in SPLITS:
            raise ValueError(f'Unknown SWE split: {split}')
        return [self._samples[p - 1] for p in self._positions[split]]

    def selection_manifest(self, split):
        """Adapt to vector.select_reports, which requires contiguous local positions."""
        rows = [dict(row, position=i) for i, row in enumerate(self._rows(split), 1)]
        return {'protocol': self.config['id'], 'split': split, 'full_positions': list(self._positions[split]),
                'dataset_metadata_sha256': self._metadata_sha, 'selection_sha256': _digest(rows),
                'samples': rows}

    def verify_source(self, bundle=None):
        """Check the original split files and reconstruct their normalized duplicate groups."""
        cfg = self.config
        source = _checked(self.root / cfg['source_definition'], cfg['source_definition_sha256'])
        if source['split_counts'] != self.counts or source['seeds'] != cfg['blranker_seeds']:
            raise ValueError('Source counts or seeds differ from the SWE protocol')
        if bundle is None:
            bundle = self.root / source['bundle']
        files = _checked(bundle / 'manifest.json', source['manifest_sha256'])['files']
        splits = {}
        for split in SPLITS:
            name = f'splits/{split}.json'
            rows = splits[split] = _checked(bundle / name, files[name]['sha256'])
            for row, expected in zip(rows, self._rows(split), strict=True):
                _check_identity(row, expected)
                identity = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
                if row['split'] != split or row['id'] != identity or _digest(row['gold']) != expected['labels_sha256']:
                    raise ValueError(f"Wrong source split, ID or labels at {expected['position']}")
        rows = [row for values in splits.values() for row in values]
        for group in duplicate_groups(rows):
            ids = sorted(rows[i]['id'] for i in group)
            group_id = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
            if len({rows[i]['split'] for i in group}) != 1 or any(rows[i]['group_id'] != group_id for i in group):
                raise ValueError('Changed or overlapping normalized SWE report group')
        return splits

    def summarize(self, split, records):
        """Score a complete split or project one audited full run onto that split."""
        selected = self._rows(split)
        if not isinstance(records, list) or any(not isinstance(r, dict) or not all(k in r for k in IDENTITY)
                                                for r in records):
            raise ValueError('Expected a JSON array of identified SWE reports')
        if len(records) == len(self._samples):
            expected = self._samples
        elif len(records) == len(selected):
            expected = selected
        else:
            raise ValueError(f'Expected all {len(selected)} {split} reports or a complete SWE run')
        # Resolve local numbering once per run. Mixed numbering or missing rows are invalid.
        by_row = {r['dataset_row']: r for r in records}
        if len(by_row) != len(expected) or by_row.keys() != {r['dataset_row'] for r in expected}:
            raise ValueError('Duplicate, missing or unexpected SWE dataset rows')
        local = all(by_row[r['dataset_row']]['position'] == i for i, r in enumerate(expected, 1))
        for i, sample in enumerate(expected, 1):
            row = by_row[sample['dataset_row']]
            _check_identity(row, dict(sample, position=i) if local else sample)
            if row.get('status') not in ('ok', 'failed'):
                raise ValueError(f"Unfinished SWE report at {sample['position']}")
        # A development summary of a full run must never score the held-out rankings.
        scores = [_sample_metrics(by_row[r['dataset_row']], r) for r in selected]
        failed = sum(by_row[r['dataset_row']]['status'] == 'failed' for r in selected)
        return {'protocol': self.config['id'], 'split': split, 'role': self.config['roles'][split],
                'reports': len(scores), 'successful': len(scores) - failed, 'failed': failed,
                'metrics': {k: mean(row[k] for row in scores) for k in FIELDS}}
