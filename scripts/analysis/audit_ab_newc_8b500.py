"""Independently audit the completed new AB+C -> 8B fixed500 experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def metrics(order, gold):
    gold = set(gold)
    ranks = [rank for rank, path in enumerate(order[:10], 1) if path in gold]
    return {'MAP@10': sum(index / rank for index, rank in enumerate(ranks, 1)) / len(gold),
            'MRR@10': 1 / ranks[0] if ranks else 0.0,
            'Top-1': int(1 in ranks), 'Top-5': int(any(r <= 5 for r in ranks)),
            'Top-10': int(bool(ranks)), 'Recall@10': len(ranks) / len(gold)}


def audit(output):
    protocol = read(output / 'protocol.json')
    cfg = protocol['config']
    status, verification = read(output / 'status.json'), read(output / 'verification.json')
    assert status['status'] == 'completed' and verification['status'] == 'passed'
    rows = read(output / 'samples.json')
    selection = read(ROOT / cfg['selection'])['samples']
    assert len(rows) == len(selection) == 500
    assert [r['position'] for r in rows] == list(range(1, 501))
    for path, expected in protocol['files_sha256'].items():
        assert sha(Path(path)) == expected, path
    for path, expected in verification['result_sha256'].items():
        assert sha(output / path) == expected, path
    identity_keys = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')
    baseline_root = ROOT / cfg['baseline']
    baseline_audit = read(baseline_root / 'independent_audit.json')
    evidence_root = ROOT / cfg['evidence_source']
    query_root = ROOT / cfg['original_query_source']
    source_checks = 0
    calls = 0
    zero = dict.fromkeys(('MAP@10', 'MRR@10', 'Top-1', 'Top-5', 'Top-10', 'Recall@10'), 0.0)
    computed = {name: [] for name in ('new_AB', 'new_pool_Max', 'new_pool_new_C', 'new_ABC_plus_8B')}
    field_names = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k', 'Top-1': 'top_1',
                   'Top-5': 'top_5', 'Top-10': 'top_10', 'Recall@10': 'recall_at_k'}
    for selected, row, item in zip(selection, rows, protocol['prepared']):
        assert all(selected[k] == row[k] for k in identity_keys)
        assert sha(output / item['file']) == item['sha256']
        prepared = read(output / item['file'])
        for path, expected in prepared['source_sha256'].items():
            assert sha(Path(path)) == expected
            source_checks += 1
        pos = row['position']
        bp = baseline_root / 'cases' / f'{pos:03d}.json'
        assert sha(bp) == baseline_audit['case_sha256'][bp.name]
        baseline = read(bp)
        folder = output / 'cases' / f'{pos:04d}'
        assert read(folder / 'record.json') == row
        for name in computed:
            if name != 'new_ABC_plus_8B':
                computed[name].append(metrics(baseline['orders'][name], baseline['gold']) if baseline['status'] == 'ok' else zero)
        if prepared['status'] == 'source_failed':
            assert pos == 308 and row['status'] == 'failed' and not list(folder.glob('call_*.json'))
            computed['new_ABC_plus_8B'].append(zero)
            continue
        original = read(query_root / 'prepared' / f'{pos:04d}.json')
        source = read(evidence_root / 'prepared' / f'{pos:03d}.json')
        order = baseline['orders']['new_pool_new_C']
        head = order[:10]
        lookup = {c['chunk_id']: c for c in source['documents']}
        evidence = {p: [{'chunk_id': cid, 'text': lookup[cid]['embedding_text']} for cid in source['chunk_ids'][p]] for p in head}
        inputs = prepared['inference']
        assert inputs == {'query': original['inference']['query'], 'candidates': head, 'evidence': evidence, 'tail': order[10:]}
        assert set(prepared['ground_truth']) == set(baseline['gold'])
        content = '\n\n'.join('FILE ' + p + '\n' + '\n\n'.join(c['text'] for c in evidence[p]) for p in sorted(head))
        user_message = 'BUG REPORT:\n' + inputs['query'] + '\n\nCANDIDATE EVIDENCE:\n' + content
        paths = sorted(folder.glob('call_*.json'))
        assert 1 <= len(paths) <= 2
        assert read(folder / 'inference_input.json')['query'] == inputs['query']
        for index, path in enumerate(paths):
            call = read(path)
            request = call['request']
            wanted = user_message
            if index:
                wanted += '\nPrevious output repeated or omitted a file. Return each path exactly once: ' + json.dumps(sorted(head))
            assert request['messages'] == [{'role': 'system', 'content': protocol['prompt']}, {'role': 'user', 'content': wanted}]
            assert request['temperature'] == 0 and request['max_new_tokens'] == 2048
            schema = request['response_schema']
            assert schema['properties']['ranked_files']['items']['enum'] == sorted(head)
            calls += 1
        if row['status'] == 'ok':
            result = read(output / row['result_file'])
            assert sha(output / row['result_file']) == row['result_sha256']
            model = json.loads(read(paths[-1])['response'])
            assert result['ranking'][:10] == model['ranked_files']
            assert len(set(result['ranking'][:10])) == len(head)
            assert set(result['ranking'][:10]) == set(head)
            assert result['ranking'][10:] == order[10:]
            m = metrics(result['ranking'], baseline['gold'])
            for key, field in field_names.items():
                assert abs(m[key] - row['metrics'][field]) < 1e-12
            assert m['Top-10'] == computed['new_pool_new_C'][-1]['Top-10']
            computed['new_ABC_plus_8B'].append(m)
        else:
            assert row['status'] == 'failed'
            computed['new_ABC_plus_8B'].append(zero)
    comparison = read(output / 'comparison.json')
    for group, indices in [('all500', range(500)), ('previous180', range(180)), ('new320', range(180, 500))]:
        for name, rows in computed.items():
            for key in zero:
                summary_key = 'MeanRecall@10' if key == 'Recall@10' else key
                assert abs(statistics.fmean(rows[i][key] for i in indices) - comparison[group][name]['metrics'][summary_key]) < 1e-12
    assert calls == read(output / 'cost.json')['calls']
    assert status['failed'] == sum(r['status'] == 'failed' for r in read(output / 'samples.json'))
    result = {'status': 'passed', 'reports': 500, 'source_hash_checks': source_checks, 'actual_model_calls': calls,
              'method_report_checks': 2000, 'successful': status['successful'], 'failed': status['failed'],
              'checks': ['exact cohort and baseline provenance', 'source-derived evidence and full original report',
                         'actual model request/schema without labels or scores', 'response-derived permutation and preserved tail',
                         'independent AP/MRR/hit/recall and cohort means', 'all failures included as zero'],
              'auditor_sha256': sha(Path(__file__)), 'protocol_sha256': sha(output / 'protocol.json'),
              'samples_sha256': sha(output / 'samples.json')}
    (output / 'independent_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/ab_newc_8b/20261125_fixed500_dual')
    parser.add_argument('--wait', action='store_true', help='Wait for the experiment, then audit automatically')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.wait:
        while True:
            state = read(output / 'status.json')['status']
            if state == 'completed':
                break
            if state == 'error':
                raise RuntimeError('Experiment stopped with an error; inspect error.json')
            time.sleep(5)
    audit(output)
