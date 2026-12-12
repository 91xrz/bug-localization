"""Independently check the three-report Bench4BL smoke, without model calls."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import collect_files, prepare_report, ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.snapshot import get_snapshot, sha256_file


def read(path):
    return json.loads(path.read_text())


def audit(root, methods):
    from datasets import load_from_disk
    selection = read(root / 'smoke_selection.json')
    if len(selection['samples']) != 3 or digest(selection['samples']) != selection['selection_sha256']:
        raise ValueError('Require the frozen three-report smoke')
    expected = {entry['dataset_row']: entry for entry in selection['samples']}
    data = load_from_disk(str(ROOT / 'datasets/bench4bl_formatted'))['test']
    base = read(ROOT / 'configs/retrieval/bench4bl/bm25.json')
    inputs = {}
    for index, entry in expected.items():
        row = data[index]
        _, gold, query = prepare_report(row, base | {'repository': row['repo_name'], 'issue_id': row['issue_id']})
        source, manifest = get_snapshot(ROOT, row['repo_name'], row['before_fix_sha'],
                                       source_provider='bench4bl_release', source_dataset=base['dataset'])
        documents, _ = collect_files(source, manifest, base)
        inputs[index] = {'gold': gold, 'query': query, 'candidates': {
            d['file_path']: d['sha256'] for d in documents}}
    reports = {}
    for method in methods:
        folder = root / 'smoke' / method
        summary, records = read(folder / 'summary.json'), read(folder / 'samples.json')
        if (summary['pending_samples'] or summary['selected_samples'] != 3 or len(records) != 3
                or {r['dataset_row'] for r in records} != set(expected)):
            raise ValueError('Incomplete or mismatched smoke: ' + method)
        checked, metrics5, hashes = [], [], {}
        for record in records:
            index = record['dataset_row']
            entry, original = expected[index], inputs[index]
            for key in ('repository', 'issue_id', 'before_fix_sha'):
                if record[key] != entry[key]:
                    raise ValueError('Report identity mismatch')
            if method == 'rrl':
                case = folder / 'cases' / f"{record['position']:05d}"
                completion = read(case / 'completion.json')
                if completion['record'] != record or sha256_file(folder / completion['payload_file']) != completion['payload_sha256']:
                    raise ValueError('RRL completion record changed')
            elif method == 'igsil':
                case = folder / 'cases' / f"{record['position']:05d}"
                completion = read(case / 'completed.json')
                if completion['record'] != record:
                    raise ValueError('IGSIL completion record changed')
                for relative, checksum in completion['files_sha256'].items():
                    if sha256_file(case / relative) != checksum:
                        raise ValueError('IGSIL artifact changed: ' + relative)
            else:
                case = folder / 'cases' / f"{record['position']:04d}"
                if read(case / 'record.json') != record:
                    raise ValueError('BLAgent merged completion record changed')
            if record['status'] == 'failed':
                checked.append({'dataset_row': index, 'status': 'failed', 'error': record['error']})
                continue
            if record['status'] != 'ok':
                raise ValueError('Nonterminal report in smoke')
            path = folder / record['result_file']
            result = read(path)
            if set(result['gold_files']) != set(original['gold']):
                raise ValueError('Original labels were removed or changed')
            ranking = result['ranking']
            if not ranking or len(ranking) != len(set(ranking)) or not set(ranking).issubset(original['candidates']):
                raise ValueError('Invalid ranking or paths outside the shared source candidates')
            if method == 'igsil' and len(ranking) > 5:
                raise ValueError('IGSIL must not fabricate a ranking tail')
            if method == 'rrl':
                saved = read(path.with_name('inputs.json'))
                if sha256_file(path.with_name('inputs.json')) != result['inputs_sha256']:
                    raise ValueError('RRL input hash mismatch')
                inventory = saved['candidates']
            else:
                saved = result
                inventory = result['candidate_files']
            if saved['query'] != original['query'] or {
                    d['file_path']: d['sha256'] for d in inventory} != original['candidates']:
                raise ValueError('Query or candidate inventory differs from original inputs')
            metric10 = ranking_metrics(ranking, original['gold'], 10)
            metric5 = ranking_metrics(ranking, original['gold'], 5)
            if metric10 != record['metrics'] or metric10 != result['metrics']:
                raise ValueError('Saved metrics do not match independently recalculated metrics')
            if method == 'igsil' and metric5 != result['metrics_at_5']:
                raise ValueError('IGSIL @5 mismatch')
            if method == 'blagent' and sha256_file(path) != record['result_sha256']:
                raise ValueError('BLAgent result hash mismatch')
            metrics5.append(metric5)
            call_paths = sorted(path.parent.glob('call_*.json')) if method != 'blagent' else sorted(case.glob('call_*.json'))
            if len(call_paths) < 2:
                raise ValueError('Smoke is missing actual model calls')
            for artifact in [path, *call_paths]:
                hashes[artifact.relative_to(folder).as_posix()] = sha256_file(artifact)
            checked.append({'dataset_row': index, 'status': 'ok', 'model_call_records': len(call_paths),
                            'ranking_length': len(ranking), 'candidate_files': len(original['candidates'])})
        rebuilt = aggregate_results(records, 10, 3)
        for key in ('successful_samples', 'failed_samples', 'metrics'):
            if rebuilt[key] != summary[key]:
                raise ValueError('Smoke summary mismatch: ' + key)
        if method == 'blagent' and read(folder / 'verification.json')['status'] != 'passed':
            raise ValueError('BLAgent process/tool audit has not passed')
        reports[method] = {
            'audit_status': 'passed', 'smoke_status': 'passed' if not summary['failed_samples'] else 'method_failures',
            'reports': 3, 'successful': summary['successful_samples'], 'failed': summary['failed_samples'],
            'cases': checked, 'metrics_at_10': rebuilt['metrics'],
            'metrics_at_5': {key: sum(m[key] for m in metrics5) / 3 for key in (
                'average_precision_at_k', 'reciprocal_rank_at_k', 'top_1', 'top_5', 'recall_at_k')},
            'artifact_sha256': hashes,
        }
    output = {'status': 'passed', 'scope': 'three fixed reports per method; execution/consistency smoke only',
              'not_benchmark_evidence': True, 'selection_sha256': selection['selection_sha256'],
              'full_run_authorized': read(root / 'execution_scope.json')['full_run_authorized'],
              'methods': reports}
    write_json(root / ('smoke_audit_' + '_'.join(methods) + '.json'), output)
    print(json.dumps({method: {k: value[k] for k in ('audit_status', 'smoke_status', 'successful', 'failed')}
                      for method, value in reports.items()}, ensure_ascii=False, indent=2))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'results/bench4bl_external/20261203_v1')
    parser.add_argument('--methods', nargs='+', choices=['rrl', 'igsil', 'blagent'], default=['rrl', 'igsil', 'blagent'])
    args = parser.parse_args()
    audit(args.run.resolve(), args.methods)
