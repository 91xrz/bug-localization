"""Live and final GHRB reporting under the user-revised successful-only denominator.

Reads the immutable inference run; never changes its inputs, outcomes or audits.
"""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.snapshot import sha256_file
from audit_bench4bl_external import METHODS, frozen_selection, inside, metric_table, require


def read(path):
    return json.loads(path.read_text())


def summarize(outcomes, expected, controller_status, audit_completed):
    """Exclude failures; only a complete, audited run can produce final scores."""
    methods = {}
    success_sets = []
    for method in METHODS:
        rows = outcomes.get(method, [])
        require(len({r['dataset_row'] for r in rows}) == len(rows) <= expected,
                'Duplicate or excess outcomes')
        require(all(r['status'] in ('ok', 'failed') for r in rows), 'Nonterminal outcome')
        successful = [row for row in rows if row['status'] == 'ok']
        excluded = [row for row in rows if row['status'] == 'failed']
        success_sets.append({row['dataset_row'] for row in successful})
        methods[method] = {
            'attempted_samples': len(rows), 'successful_samples': len(successful),
            'excluded_failed_samples': len(excluded), 'pending_samples': expected - len(rows),
            'denominator': len(successful),
            'metrics_at_5': metric_table(successful, len(successful), 5) if successful else None,
            'metrics_at_10': metric_table(successful, len(successful), 10) if successful else None,
            'included_dataset_rows': sorted(row['dataset_row'] for row in successful),
            'excluded_failures': excluded,
        }
    common = set.intersection(*success_sets)
    paired = {}
    for method in METHODS:
        rows = [r for r in outcomes.get(method, []) if r['dataset_row'] in common]
        paired[method] = {f'metrics_at_{k}': metric_table(rows, len(common), k) if common else None
                          for k in (5, 10)}
    all_finished = all(m['pending_samples'] == 0 for m in methods.values())
    final = (all_finished and audit_completed
             and controller_status in ('completed', 'completed_with_failures'))
    state = ('completed' if final else 'stopped' if controller_status == 'stopped'
             else 'awaiting_final_audit' if all_finished else 'partial')
    return {'status': state, 'is_final': final, 'selected_samples': expected,
            'denominator_policy': 'Successful executions only; failed and pending reports excluded from metrics',
            'methods': methods,
            'common_successful_samples': {'denominator': len(common), 'dataset_rows': sorted(common),
                'is_final': final, 'methods': paired},
            'interpretation': 'Per-method metrics use potentially different subsets; the common-success table uses identical reports. A valid ranking with no hit remains a successful zero-score outcome.'}


def terminal_payload(folder, method, record):
    """Read only committed outcomes; live reporting does not repeat full audits."""
    width = 4 if method == 'blagent' else 5
    case = folder / 'cases' / f"{record['position']:0{width}d}"
    marker = read(case / {'rrl': 'completion.json', 'igsil': 'completed.json', 'blagent': 'record.json'}[method])
    require((marker if method == 'blagent' else marker['record']) == record,
            'Outcome does not match its terminal completion record')
    if method == 'rrl':
        path = inside(folder, marker['payload_file'])
        checksum = marker['payload_sha256']
    elif method == 'igsil':
        name = 'result.json' if record['status'] == 'ok' else 'error.json'
        paths = [(name_, checksum) for name_, checksum in marker['files_sha256'].items() if Path(name_).name == name]
        require(len(paths) == 1, 'IGSIL terminal payload is missing or ambiguous')
        path, checksum = inside(case, paths[0][0]), paths[0][1]
    else:
        path = inside(folder, record['result_file']) if record['status'] == 'ok' else case / 'error.json'
        checksum = record.get('result_sha256') if record['status'] == 'ok' else None
    if checksum:
        require(sha256_file(path) == checksum, 'Terminal payload checksum mismatch')
    payload = read(path)
    require(all(payload[k] == record[k] for k in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')),
            'Terminal payload identity changed')
    if record['status'] == 'ok':
        require(path.resolve() == inside(folder, record['result_file']), 'Successful result pointer differs from completion record')
    else:
        require(payload.get('error') == record['error'] and payload.get('error_type') == record['error_type'],
                'Failed outcome diagnostic differs from completion record')
    return path, payload


def verify_final_seals(run, comparison):
    """Bind final revised metrics to the exact artifacts independently audited."""
    for method in METHODS:
        folder = run / method
        seal = folder / 'independent_audit_artifacts.json'
        require(sha256_file(seal) == comparison['methods'][method]['artifact_seal_sha256'],
                'Final independent audit seal changed')
        for relative, checksum in read(seal).items():
            require(sha256_file(folder / relative) == checksum,
                    'Result artifacts changed after the independent final audit')


def load_outcomes(run, dataset, selection):
    expected = {row['dataset_row']: row for row in selection['samples']}
    outcomes, artifacts = {}, {}
    for method in METHODS:
        folder = run / method
        path = folder / 'samples.json'
        records = read(path) if path.exists() else []
        outcomes[method] = []
        for record in records:
            entry = expected[record['dataset_row']]
            require(all(record[k] == entry[k] for k in ('repository', 'issue_id', 'before_fix_sha')),
                    'Report identity changed')
            require(record['position'] == entry['position'], 'Report position changed')
            result_path, result = terminal_payload(folder, method, record)
            artifacts[str(result_path)] = sha256_file(result_path)
            item = {k: record[k] for k in ('dataset_row', 'repository', 'issue_id', 'status')}
            if record['status'] == 'ok':
                gold = ast.literal_eval(dataset[record['dataset_row']]['updated_files'])
                ranking = result['ranking']
                require(result['gold_files'] == gold, 'Original gold labels changed')
                require(ranking and len(ranking) == len(set(ranking)), 'Invalid successful ranking')
                if method == 'igsil':
                    require(len(ranking) <= 5, 'IGSIL ranking must retain its native length')
                for k in (5, 10):
                    item[f'metrics_at_{k}'] = ranking_metrics(ranking, gold, k)
                require(item['metrics_at_10'] == record['metrics'] == result['metrics'], 'Metrics mismatch')
            elif record['status'] == 'failed':
                item.update(error_type=record['error_type'], error=record['error'])
            else:
                raise ValueError('Nonterminal record in completed-outcome list')
            outcomes[method].append(item)
    return outcomes, artifacts


def render(report):
    lines = ['# GHRB成功样本统计', '',
             '统计时间：' + report['updated_at'], '',
             '状态：' + ('全量完成并通过审计' if report['is_final'] else '尚未完成，以下仅为阶段统计'), '',
             '失败样本不计入指标分母；正常输出排名但未命中的样本仍计入。', '',
             '| 方法 | 成功／分母 | 排除失败 | 待运行 | MAP@10 | MRR@10 | Top1 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def values(metrics):
        return ' | '.join(f'{metrics[k]:.6f}' if metrics is not None else '—'
                          for k in ('MAP@10', 'MRR@10', 'Top-1'))
    for name, item in report['methods'].items():
        lines.append(f"| {name} | {item['denominator']} | {item['excluded_failed_samples']} | {item['pending_samples']} | {values(item['metrics_at_10'])} |")
    common = report['common_successful_samples']
    lines += ['', f"三方法均成功的共同样本：{common['denominator']}条。各方法单独成功集合可能不同；下表用于同样本直接比较。", '',
              '| 方法 | MAP@10 | MRR@10 | Top1 |', '| --- | ---: | ---: | ---: |']
    for method, item in common['methods'].items():
        lines.append(f"| {method} | {values(item['metrics_at_10'])} |")
    lines += ['', '完整排除清单、@5／@10指标与共同样本ID见同目录的report.json。', '']
    return '\n'.join(lines)


def generate(run):
    _, dataset, selection, _ = frozen_selection(ROOT, run, 'full', 'ghrb_formatted')
    outcomes, artifacts = load_outcomes(run, dataset, selection)
    control = read(run / 'launch/status.json')
    audit_path = run / 'comparison.json'
    audit = read(audit_path) if audit_path.exists() else {}
    audited = (audit.get('status') == 'completed' and audit.get('phase') == 'full'
               and audit.get('dataset') == 'ghrb_formatted'
               and audit.get('selected_samples') == len(selection['samples'])
               and audit.get('selection_sha256') == selection['selection_sha256']
               and all(audit.get('methods', {}).get(m, {}).get('status') == 'passed' for m in METHODS))
    if audited and control['status'] in ('completed', 'completed_with_failures'):
        verify_final_seals(run, audit)
    report = summarize(outcomes, len(selection['samples']), control['status'], audited)
    report.update(updated_at=datetime.now(timezone.utc).isoformat(),
                  selection_sha256=selection['selection_sha256'],
                  policy_revision=read(run / 'reporting_revision.json'),
                  implementation_sha256=sha256_file(Path(__file__)),
                  terminal_payload_files_sha256=artifacts,
                  original_audit_sha256=sha256_file(audit_path) if audited else None)
    output = run / 'reporting_success_only'
    output.mkdir(exist_ok=True)
    write_json(output / 'report.json', report)
    temp = output / 'report.md.tmp'
    temp.write_text(render(report))
    temp.replace(output / 'report.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'results/ghrb_external/20261203_v1')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args()
    implementation = sha256_file(Path(__file__))
    while True:
        require(sha256_file(Path(__file__)) == implementation, 'Reporting implementation changed during watch')
        report = generate(args.run.resolve())
        print(json.dumps({'status': report['status'], 'counts': {
            m: {k: v[k] for k in ('successful_samples', 'excluded_failed_samples', 'pending_samples')}
            for m, v in report['methods'].items()}}, ensure_ascii=False), flush=True)
        if not args.watch or report['is_final'] or report['status'] == 'stopped':
            break
        time.sleep(max(1, args.interval))
