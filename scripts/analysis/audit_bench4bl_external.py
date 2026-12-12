"""Independently verify frozen external-baseline results and compare @5/@10."""
import argparse
import ast
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file

METHODS = ('rrl', 'igsil', 'blagent')
IDENTITY = ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), 'Artifact escaped its result directory')
    return path


def frozen_selection(project, run, phase, dataset='bench4bl_formatted'):
    from datasets import load_from_disk
    base = read(project / 'configs/retrieval' / ('ghrb' if dataset == 'ghrb_formatted' else 'bench4bl') / 'bm25.json')
    data = load_from_disk(str(project / 'datasets' / dataset))[base['split']]
    full = read(run / 'selection.json')
    selection = read(run / 'smoke_selection.json') if phase == 'smoke' else full
    count = 134 if dataset == 'ghrb_formatted' else 9459
    require(len(data) == len(full['samples']) == count, 'Full frozen dataset denominator changed')
    require([e['dataset_row'] for e in full['samples']] == list(range(count)), 'Full selection is not original dataset order')
    for manifest in (full, selection):
        require(manifest['dataset_metadata_sha256'] == sha256_file(project / 'datasets' / dataset / base['split'] / 'dataset_info.json'), 'Dataset metadata mismatch')
        require(digest(manifest['samples']) == manifest['selection_sha256'], 'Selection checksum mismatch')
        seen = set()
        for position, entry in enumerate(manifest['samples'], 1):
            row = data[entry['dataset_row']]
            expected = {'position': position, 'dataset_row': entry['dataset_row'], 'repository': row['repo_name'],
                'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
                'query_sha256': hashlib.sha256(json.dumps({f: row.get(f) for f in base['query_fields']}, sort_keys=True).encode()).hexdigest(),
                'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()}
            require(entry == expected and entry['dataset_row'] not in seen, 'Frozen report identity/query/gold mismatch')
            seen.add(entry['dataset_row'])
    return base, data, full, selection


def metric_table(rows, denominator, cutoff):
    names = {f'MAP@{cutoff}': 'average_precision_at_k', f'MRR@{cutoff}': 'reciprocal_rank_at_k',
             'Top-1': 'top_1', 'Top-5': 'top_5', f'MeanRecall@{cutoff}': 'recall_at_k'}
    if cutoff == 10:
        names['Top-10'] = 'top_10'
    return {name: sum(row.get(f'metrics_at_{cutoff}', {}).get(field, 0) for row in rows) / denominator
            for name, field in names.items()}


@lru_cache(maxsize=8)
def original_candidates(project, repository, commit, serialized_base):
    base = json.loads(serialized_base)
    if base['dataset'] == 'ghrb_formatted':
        from bug_localization.ghrb_inputs import get_snapshot, collect_files
    else:
        from bug_localization.snapshot import get_snapshot
        from bug_localization.bm25 import collect_files
    source, snapshot = get_snapshot(project, repository, commit,
        source_provider=base.get('source_provider'), source_dataset=base['dataset'])
    documents, _ = collect_files(source, snapshot, base)
    return [{'file_path': doc['file_path'], 'sha256': doc['sha256'],
             'utf8_sha256': hashlib.sha256(doc['content'].encode()).hexdigest()} for doc in documents]


def verify_inventory(saved, original, normalized=False):
    keys = ('file_path', 'sha256', 'utf8_sha256') if normalized else ('file_path', 'sha256')
    require([{key: row[key] for key in keys} for row in saved] ==
            [{key: row[key] for key in keys} for row in original], 'Saved candidate inventory differs from verified original source')


def verify_method_failure(method, payload, path, calls):
    require(bool(payload.get('error')), 'Failure lacks diagnostic; cannot count it as a terminal zero')
    require(not (path.parent / 'infrastructure_error.json').exists(), 'Infrastructure failure cannot be a terminal zero')
    if method == 'rrl':
        from bug_localization.rrl_ghrb import MODEL_FAILURE_MESSAGES
        require(payload.get('error_type') == 'BudgetExceeded' or (
            payload.get('error_type') == 'ValueError' and payload['error'] in MODEL_FAILURE_MESSAGES),
            'Unknown RRL exception is not a verified model outcome')
        require(all(read(call).get('status') != 'failed' or
                    read(call).get('error') == 'Local RRL model returned an empty response' for call in calls),
                'RRL transport/response decoding failure cannot be a terminal zero')
    elif method == 'igsil':
        require(payload.get('error_type') == 'MethodFailure', 'IGSIL infrastructure error was finalized')
    else:
        messages = {'BLAgent per-case model call budget exceeded', 'BLAgent context overflow; no silent truncation',
            'Inference truncated or exhausted the output budget', 'Empty model response',
            'Both BLAgent query transformations must succeed', 'Agent requested a file outside the retrieved candidates',
            'SAS returned scores without any real skeleton inspection', 'SAS output remains invalid after bounded correction',
            'No successful skeleton inspection; cannot finalize SAS',
            'EAR report plus evidence exceeds context even after explicit compaction', 'EAR correction prompt exceeds context',
            'Original bug report leaves no EAR evidence budget', 'Exact EAR anchors exceed per-file budget'}
        known = payload.get('error_type') == 'ValueError' and payload['error'] in messages
        parsed = payload.get('error_type') in ('ValueError', 'JSONDecodeError', 'KeyError', 'TypeError') and 'in parse_ranking' in payload.get('traceback', '')
        require(known or parsed, 'Unknown BLAgent exception is not a verified model outcome')
    transport = {'HTTPError', 'URLError', 'TimeoutError', 'ConnectionError', 'ConnectionResetError', 'OSError'}
    require(all(read(call).get('error_type') not in transport for call in calls), 'Failed model transport cannot be a terminal zero')


def terminal_payload(folder, method, record, fingerprints):
    position = record['position']
    case = folder / 'cases' / f'{position:05d}' if method != 'blagent' else folder / 'cases' / f'{position:04d}'
    marker = case / {'rrl': 'completion.json', 'igsil': 'completed.json', 'blagent': 'record.json'}[method]
    saved = read(marker)
    fingerprints[marker.relative_to(folder).as_posix()] = sha256_file(marker)
    require((saved if method == 'blagent' else saved['record']) == record, 'Completion marker differs from aggregate record')
    if method == 'rrl':
        path = inside(folder, saved['payload_file'])
        require(sha256_file(path) == saved['payload_sha256'], 'RRL terminal payload checksum mismatch')
        for name, checksum in saved.get('attempt_files_sha256', {}).items():
            require(sha256_file(inside(case, name)) == checksum, 'RRL attempt checksum mismatch')
    elif method == 'igsil':
        hashes = saved['files_sha256']
        require(bool(hashes), 'IGSIL terminal marker has no artifact hashes')
        for name, checksum in hashes.items():
            require(sha256_file(inside(case, name)) == checksum, 'IGSIL artifact checksum mismatch')
        paths = [case / name for name in hashes if Path(name).name == ('result.json' if record['status'] == 'ok' else 'error.json')]
        require(len(paths) == 1, 'IGSIL terminal payload missing or ambiguous')
        path = paths[0]
    else:
        path = inside(folder, record['result_file']) if record['status'] == 'ok' else case / 'error.json'
        if record['status'] == 'ok':
            require(sha256_file(path) == record['result_sha256'], 'BLAgent terminal result checksum mismatch')
    if record['status'] == 'ok':
        require(path.resolve() == inside(folder, record['result_file']), 'Terminal result pointer mismatch')
    # Seal all selected-attempt artifacts. RRL/BLAgent historical call JSON did
    # not include a full-file hash; the audit reports this boundary explicitly.
    for artifact in sorted(path.parent.rglob('*')):
        if artifact.is_file() and not artifact.name.endswith('.tmp'):
            fingerprints[artifact.relative_to(folder).as_posix()] = sha256_file(artifact)
    calls = sorted(path.parent.glob('call_*.json'))
    for call_path in calls:
        call = read(call_path)
        require(isinstance(call.get('request'), dict), 'Call missing request')
        if 'request_sha256' in call:
            require(digest(call['request']) == call['request_sha256'], 'Model request checksum mismatch')
        if record['status'] == 'ok':
            require(call.get('status') == 'ok', 'Successful case contains an unsuccessful model call')
    payload = read(path)
    require(all(payload.get(k) == record[k] for k in IDENTITY), 'Terminal payload identity mismatch')
    if record['status'] == 'ok':
        require(bool(calls) and len(calls) == payload['model_calls'], 'Successful result model-call count mismatch')
    return case, path, payload, calls


def audit_method(run, phase, method, base, data, full, selection, project=ROOT):
    folder = run / 'smoke' / method if phase == 'smoke' else run / method
    records, summary = read(folder / 'samples.json'), read(folder / 'summary.json')
    expected = {entry['dataset_row']: entry for entry in selection['samples']}
    require(len(records) == len(expected) and {r['dataset_row'] for r in records} == set(expected), 'Missing/duplicate/unexpected samples; final audit refused')
    require(summary['pending_samples'] == 0 and summary['attempted_samples'] == summary['selected_samples'] == len(expected), 'Summary is not complete on the frozen denominator')
    require(summary['status'] in ('completed', 'completed_with_failures'), 'Run does not have a terminal summary')
    fingerprints = {name: sha256_file(folder / name) for name in ('samples.json', 'summary.json', 'selection.json')}
    if method == 'rrl':
        identity = read(folder / 'run_identity.json')
        require(read(folder / 'selection.json') == full, 'RRL master selection changed')
        require(set(identity['active_positions']) == {entry['dataset_row'] + 1 for entry in expected.values()}, 'RRL active positions mismatch')
        fingerprints['run_identity.json'] = sha256_file(folder / 'run_identity.json')
    else:
        require(read(folder / 'selection.json') == selection, 'Method frozen selection changed')
        name = 'protocol.json' if method == 'igsil' else 'provenance.json'
        provenance = read(folder / name)
        if method == 'blagent':
            require(provenance['identity_sha256'] == digest(provenance['identity']), 'BLAgent provenance checksum mismatch')
            for index, checksum in enumerate(provenance.get('worker_provenance_sha256', [])):
                require(sha256_file(folder / 'workers' / str(index) / 'provenance.json') == checksum, 'BLAgent worker provenance checksum mismatch')
        fingerprints[name] = sha256_file(folder / name)
    outcomes = []
    for record in records:
        entry = expected[record['dataset_row']]
        require(all(record[k] == entry[k] for k in IDENTITY), 'Record identity differs from original dataset')
        require(record['position'] == (entry['dataset_row'] + 1 if method == 'rrl' else entry['position']), 'Record position differs from frozen selection')
        require(record['status'] in ('ok', 'failed'), 'Nonterminal record')
        row = data[record['dataset_row']]
        gold = ast.literal_eval(row['updated_files'])
        query = '\n'.join(row.get(field) or '' for field in base['query_fields']).strip()
        original = original_candidates(project, row['repo_name'], row['before_fix_sha'], json.dumps(base, sort_keys=True))
        case, path, payload, calls = terminal_payload(folder, method, record, fingerprints)
        if calls:
            messages = read(calls[0])['request'].get('messages', [])
            require(any(query in message.get('content', '') for message in messages), 'First model call omitted or changed the original report')
        if method == 'rrl':
            saved_inputs = read(path.parent / 'inputs.json')
            require(saved_inputs['query'] == query, 'RRL input query changed')
            verify_inventory(saved_inputs['candidates'], original, normalized=True)
        elif method == 'blagent':
            saved_inputs = read(case / 'inputs.json')
            require(saved_inputs['query'] == query, 'BLAgent input query changed')
            verify_inventory(saved_inputs['candidate_files'], original)
        else:
            saved_inputs = read(path.parent / 'input.json')
            saved_entry = saved_inputs['selection_entry']
            require(saved_entry == entry, 'IGSIL frozen input query/label identity changed')
            if base['dataset'] == 'ghrb_formatted':
                require(saved_inputs['query'] == query and saved_inputs['gold_files'] == gold, 'IGSIL saved input report/gold changed')
                verify_inventory(saved_inputs['candidate_files'], original)
        if 'gold_files' in saved_inputs:
            require(saved_inputs['gold_files'] == gold, 'Saved input gold changed')
        if base['dataset'] == 'ghrb_formatted':
            require(saved_inputs.get('gold_files') == gold, 'GHRB terminal outcome lacks original input gold')
        item = {**entry, 'status': record['status']}
        if record['status'] == 'ok':
            if method == 'rrl':
                inputs_path = path.parent / 'inputs.json'
                require(sha256_file(inputs_path) == payload['inputs_sha256'], 'RRL input checksum mismatch')
                inputs = read(inputs_path)
                candidates = inputs['candidates']
                actual_query = inputs['query']
            else:
                candidates, actual_query = payload['candidate_files'], payload['query']
            require(actual_query == query and payload['gold_files'] == gold, 'Saved query/gold differs from original dataset')
            verify_inventory(candidates, original, normalized=method == 'rrl')
            ranking = payload['ranking']
            require(isinstance(ranking, list) and ranking and len(ranking) == len(set(ranking)), 'Ranking missing or duplicated')
            require(set(ranking).issubset({c['file_path'] for c in candidates}), 'Ranking escaped source candidates')
            if method == 'igsil':
                require(len(ranking) <= 5, 'IGSIL ranking unexpectedly has an appended tail')
            for cutoff in (5, 10):
                item[f'metrics_at_{cutoff}'] = ranking_metrics(ranking, gold, cutoff)
            require(item['metrics_at_10'] == record['metrics'] == payload['metrics'], 'Saved @10 metrics mismatch')
            if 'metrics_at_5' in payload:
                require(item['metrics_at_5'] == payload['metrics_at_5'] == record['metrics_at_5'], 'Saved @5 metrics mismatch')
            item['ranking_length'] = len(ranking)
        else:
            verify_method_failure(method, payload, path, calls)
            # Failed outcomes contribute exactly zero at both cutoffs.
            item['error'] = payload['error']
        outcomes.append(item)
    recalculated = aggregate_results(records, 10, len(expected))
    require(recalculated['metrics'] == summary['metrics'], 'Summary @10 metrics mismatch')
    require(recalculated['failed_samples'] == summary['failed_samples'] and recalculated['successful_samples'] == summary['successful_samples'], 'Summary failure denominator mismatch')
    seal_path = folder / 'independent_audit_artifacts.json'
    if seal_path.exists():
        require(read(seal_path) == fingerprints, 'Artifacts changed since the first independent audit')
    else:
        write_json(seal_path, fingerprints)
    report = {'status': 'passed', 'method': method, 'phase': phase, 'selected_samples': len(expected),
        'successful_samples': recalculated['successful_samples'], 'failed_samples': recalculated['failed_samples'],
        'pending_samples': 0, 'selection_sha256': selection['selection_sha256'],
        'metrics_at_5': metric_table(outcomes, len(expected), 5), 'metrics_at_10': metric_table(outcomes, len(expected), 10),
        'failure_policy': 'Failed reports contribute zero; all frozen reports remain in the denominator',
        'ranking_policy': 'Saved ranking only, without candidate-tail supplementation',
        'source_audit': 'Candidate paths, raw source SHA256 and RRL normalized-content SHA256 recomputed from verified original snapshots, including failed cases',
        'call_hash_boundary': 'IGSIL/GHRB-RRL completion hashes verified when present; historical RRL/BLAgent calls sealed at first audit, plus existing request hashes checked',
        'artifact_seal_sha256': sha256_file(seal_path), 'samples': outcomes,
        'auditor_sha256': sha256_file(Path(__file__)), 'audited_at': datetime.now(timezone.utc).isoformat()}
    write_json(folder / 'independent_audit.json', report)
    return report


def audit(run, phase, methods, project=ROOT, dataset='bench4bl_formatted'):
    run = Path(run).resolve()
    base, data, full, selection = frozen_selection(project, run, phase, dataset)
    reports = {method: audit_method(run, phase, method, base, data, full, selection, project) for method in methods}
    parent = run / 'smoke' if phase == 'smoke' else run
    # Include previously audited methods only after revalidation of their seals.
    for method in METHODS:
        if method not in reports and (parent / method / 'independent_audit.json').exists():
            reports[method] = audit_method(run, phase, method, base, data, full, selection, project)
    comparison = {'status': 'completed' if set(reports) == set(METHODS) else 'partial_methods',
        'dataset': dataset, 'phase': phase, 'selected_samples': len(selection['samples']),
        'selection_sha256': selection['selection_sha256'], 'pending_methods': [m for m in METHODS if m not in reports],
        'methods': {method: {k: report[k] for k in ('status', 'selected_samples', 'successful_samples', 'failed_samples',
                    'pending_samples', 'metrics_at_5', 'metrics_at_10', 'artifact_seal_sha256')} for method, report in reports.items()}}
    write_json(parent / 'comparison.json', comparison)
    return comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=('smoke', 'full'), required=True)
    parser.add_argument('--methods', choices=METHODS, nargs='+', required=True)
    parser.add_argument('--dataset', choices=('bench4bl_formatted', 'ghrb_formatted'), default='bench4bl_formatted')
    args = parser.parse_args()
    print(json.dumps(audit(ROOT / args.run, args.phase, args.methods, dataset=args.dataset), ensure_ascii=False, indent=2))
