"""Append fresh Qwen3-8B reranking to the frozen new AB+C on the same 500 reports."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
from datetime import datetime, timedelta, timezone
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from pilot_c3_joint import PROMPT, ServerGenerator, infer
from bug_localization.batch import aggregate_results, write_json
from bug_localization.blagent_recovery import json_object
from bug_localization.blagent_runtime import request_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.paired_statistics import IDENTITY, analyze, values
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/ab_newc_8b500.json'
CONTROLS = ('new_AB', 'new_pool_Max', 'new_pool_new_C')


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def checked(path, expected):
    if sha256_file(path) != expected:
        raise ValueError('Source checksum mismatch: ' + str(path))
    return read(path)


def same_sample(a, b, fields=IDENTITY):
    if any(a[k] != b[k] for k in fields):
        raise ValueError('Sample identity mismatch')


def inference_inputs(query, ranking, documents, chunk_ids, head=10):
    """Only the report, fixed ranking, and selected source code cross this boundary."""
    if len(ranking) != len(set(ranking)) or len(ranking) > 50 or not ranking:
        raise ValueError('Invalid baseline ranking')
    lookup = {c['chunk_id']: c for c in documents}
    paths = ranking[:head]
    evidence = {}
    for path in paths:
        ids = chunk_ids[path]
        if not 1 <= len(ids) <= 3 or len(set(ids)) != len(ids):
            raise ValueError('Invalid selected evidence')
        if any(lookup[cid]['file_path'] != path for cid in ids):
            raise ValueError('Evidence belongs to another file')
        evidence[path] = [{'chunk_id': cid, 'text': lookup[cid]['embedding_text']} for cid in ids]
    return {'query': query, 'candidates': paths, 'evidence': evidence, 'tail': ranking[head:]}


def prepare(output, config_path):
    cfg = read(config_path)
    if cfg['head'] != 10 or cfg['baseline_method'] != 'new_pool_new_C':
        raise ValueError('Require the frozen new AB+C Top10 experiment')
    baseline = ROOT / cfg['baseline']
    evidence_root = ROOT / cfg['evidence_source']
    query_root = ROOT / cfg['original_query_source']
    selection = read(ROOT / cfg['selection'])
    samples = selection['samples']
    if len(samples) != 500 or [s['position'] for s in samples] != list(range(1, 501)):
        raise ValueError('Require the original fixed500 in original order')
    for folder in (baseline, evidence_root, query_root):
        if read(folder / 'verification.json')['status'] != 'passed':
            raise ValueError('Unaudited source: ' + str(folder))
    audit = read(baseline / 'independent_audit.json')
    if audit['status'] != 'passed':
        raise ValueError('Baseline independent audit did not pass')
    if selection != read(baseline / 'selection.json') or selection != read(query_root / 'selection.json'):
        raise ValueError('Selection changed between experiments')
    evidence_index = {r['position']: r for r in read(evidence_root / 'prepared_index.json')}
    query_index = {r['position']: r for r in read(query_root / 'protocol.json')['prepared']}
    files = [config_path, Path(__file__), ROOT / cfg['selection'],
             ROOT / 'configs/baselines/current.json', ROOT / 'configs/baselines/ab_structure_v1.json',
             baseline / 'independent_audit.json', baseline / 'summary.json',
             evidence_root / 'prepared_index.json', ROOT / cfg['generator']['server_manifest'],
             Path(__file__).with_name('pilot_c3_joint.py'),
             ROOT / '.runtime/llama/rrl-cuda-build/bin/llama-server']
    for folder in (baseline, evidence_root, query_root):
        files += [folder / 'verification.json', folder / 'protocol.json']
    files += [ROOT / 'src/bug_localization' / (name + '.py') for name in
              ('blagent_runtime', 'blagent_recovery', 'batch', 'bm25', 'paired_statistics', 'embeddings', 'snapshot')]
    entries = []
    controls = {m: [] for m in CONTROLS}
    for sample in samples:
        pos = sample['position']
        case_path = baseline / 'cases' / f'{pos:03d}.json'
        case = checked(case_path, audit['case_sha256'][case_path.name])
        same_sample(sample, case, ('position', *IDENTITY[:4]))
        ei, qi = evidence_index[pos], query_index[pos]
        ep, qp = evidence_root / ei['path'], query_root / qi['file']
        evidence, original = checked(ep, ei['sha256']), checked(qp, qi['sha256'])
        same_sample(sample, evidence)
        same_sample(sample, original['sample'])
        sources = {str(p.resolve()): sha256_file(p) for p in (case_path, ep, qp)}
        if case['status'] != 'ok':
            if pos != 308 or evidence['status'] != 'failed' or original['status'] != 'source_failed':
                raise ValueError('Unexpected upstream failure')
            entry = {'sample': sample, 'status': 'source_failed', 'source_sha256': sources,
                     'error': 'Existing hypothesis generation failure; retained as zero'}
        else:
            if evidence['status'] != 'ok' or original['status'] != 'ready':
                raise ValueError('Unpaired successful source')
            if set(case['gold']) != set(evidence['ground_truth']) or set(case['gold']) != set(original['ground_truth']):
                raise ValueError('Labels differ across sources')
            if case['orders']['new_AB'] != evidence['new_order']:
                raise ValueError('Baseline candidate pool changed')
            order = case['orders'][cfg['baseline_method']]
            if set(order) != set(evidence['new_order']):
                raise ValueError('New C changed the candidate inventory')
            if set(order[:10]) != set(case['orders']['new_pool_Max'][:10]):
                raise ValueError('New C head membership changed')
            inputs = inference_inputs(original['inference']['query'], order,
                                      evidence['documents'], evidence['chunk_ids'], cfg['head'])
            entry = {'sample': sample, 'status': 'ready', 'inference': inputs,
                     'ground_truth': case['gold'], 'missing_gold': evidence['missing_gold'],
                     'source_sha256': sources}
        for method in CONTROLS:
            row = {**sample, 'status': case['status']}
            if case['status'] == 'ok':
                metrics = ranking_metrics(case['orders'][method], case['gold'], 10)
                if any(case['metrics'][method].get(key) != value for key, value in metrics.items()):
                    raise ValueError('Baseline metric recomputation differs')
                row.update(metrics=metrics, missing_gold=evidence['missing_gold'])
            else:
                row.update(error_type='SourceDependencyFailure', error=entry['error'])
            controls[method].append(row)
        target = output / 'prepared' / f'{pos:04d}.json'
        if target.exists() and read(target) != entry:
            raise ValueError('Prepared inputs changed; use a new output directory')
        save(target, entry)
        entries.append({'position': pos, 'file': str(target.relative_to(output)), 'sha256': sha256_file(target)})
        if pos % 100 == 0:
            print(f'Prepared and source-verified {pos}/500', flush=True)
    expected = read(baseline / 'summary.json')
    for method, rows in controls.items():
        metrics = aggregate_results(rows, 10)['metrics']
        for key, old_key in [('MAP@10', 'MAP@10'), ('MRR@10', 'MRR@10'), ('Top-1', 'Top1'), ('Top-10', 'Top10')]:
            if abs(metrics[key] - expected[method][old_key]) > 1e-12:
                raise ValueError('Published baseline metrics not reproduced')
    save(output / 'controls.json', controls)
    files.append(output / 'controls.json')
    protocol = {'config': cfg, 'prompt': PROMPT, 'selected': 500, 'expected_upstream_failures': [308],
                'prepared': entries, 'files_sha256': {str(p.resolve()): sha256_file(p) for p in files}}
    if (output / 'protocol.json').exists() and read(output / 'protocol.json') != protocol:
        raise ValueError('Frozen protocol changed')
    save(output / 'protocol.json', protocol)
    save(output / 'selection.json', selection)
    save(output / 'status.json', {'status': 'prepared', 'selected': 500, 'updated_at': now()})


def verify(output):
    protocol = read(output / 'protocol.json')
    for path, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError('Frozen file changed: ' + path)
    for item in protocol['prepared']:
        entry = checked(output / item['file'], item['sha256'])
        for path, checksum in entry['source_sha256'].items():
            if sha256_file(Path(path)) != checksum:
                raise ValueError('Prepared source changed: ' + path)
    return protocol


def run(output):
    protocol = verify(output)
    generator = ServerGenerator(ROOT, protocol['config']['generator'])
    identity = output / 'generator_identity.json'
    if identity.exists() and read(identity) != generator.identity:
        raise ValueError('Generator identity changed')
    save(identity, generator.identity)
    def work(item):
        entry = checked(output / item['file'], item['sha256'])
        sample = entry['sample']
        folder = output / 'cases' / f'{sample["position"]:04d}'
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder / 'record.json'
        if record_path.exists():
            record = read(record_path)
            same_sample(sample, record)
            if record['prepared_sha256'] != item['sha256']:
                raise ValueError('Checkpoint inputs changed')
            if record['status'] == 'ok':
                checked(output / record['result_file'], record['result_sha256'])
        else:
            begin = time.monotonic()
            record = {**sample, 'prepared_sha256': item['sha256']}
            if entry['status'] == 'source_failed':
                record.update(status='failed', error_type='SourceDependencyFailure', error=entry['error'])
            else:
                g = copy.copy(generator)
                g.start_case(folder)
                inputs = entry['inference']
                try:
                    ranked, reasoning = infer(g, inputs['query'], inputs['candidates'], inputs['evidence'], folder)
                except (OSError, ConnectionError, TimeoutError, RuntimeError):
                    save(folder / 'infrastructure_error.json', {'traceback': traceback.format_exc()})
                    raise
                except ValueError as exc:
                    if not any(text in str(exc) for text in ('exact candidate permutation', 'context overflow',
                                                            'exhausted the output budget', 'Empty model response')):
                        raise
                    record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                else:
                    ranking = ranked + inputs['tail']
                    result = {'ranking': ranking, 'reasoning': reasoning, 'ground_truth': entry['ground_truth'],
                              'metrics': ranking_metrics(ranking, entry['ground_truth'], 10), 'model_calls': g.calls}
                    save(folder / 'result.json', result)
                    record.update(status='ok', metrics=result['metrics'], missing_gold=entry['missing_gold'],
                                  result_file=str((folder / 'result.json').relative_to(output)),
                                  result_sha256=sha256_file(folder / 'result.json'))
            record['elapsed_seconds'] = time.monotonic() - begin
            save(record_path, record)
        return record
    records = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=protocol['config']['generator']['server_slots']) as pool:
        futures = [pool.submit(work, item) for item in protocol['prepared']]
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
            records.sort(key=lambda r: r['position'])
            summary = aggregate_results(records, 10, 500)
            summary['wall_seconds_this_invocation'] = time.monotonic() - started
            save(output / 'samples.json', records)
            save(output / 'summary.json', summary)
            save(output / 'status.json', {'status': 'running', 'processed': len(records), 'selected': 500,
                 'successful': summary['successful_samples'], 'failed': summary['failed_samples'],
                 'updated_at': now(), 'wall_seconds_this_invocation': summary['wall_seconds_this_invocation']})
            print(f'{len(records)}/500 successful={summary["successful_samples"]} failed={summary["failed_samples"]}', flush=True)
    finalize(output)


def cluster_sensitivity(rows, deltas):
    import numpy as np
    d = np.asarray(deltas)
    groups = [np.array([i for i, r in enumerate(rows) if r['repository'] == p])
              for p in sorted({r['repository'] for r in rows})]
    totals = np.array([d[ix].sum() for ix in groups])
    counts = np.array([len(ix) for ix in groups])
    rng = np.random.default_rng(20261125)
    selected = rng.integers(0, len(groups), (5000, len(groups)))
    boots = totals[selected].sum(axis=1) / counts[selected].sum(axis=1)
    nulls = np.array([np.dot(signs, totals) / len(rows) for signs in itertools.product((-1, 1), repeat=len(groups))])
    return {'projects': len(groups), 'delta': float(d.mean()),
            'ci95_project_cluster_bootstrap': np.quantile(boots, [.025, .975]).tolist(),
            'p_exact_project_sign_flip': float((np.abs(nulls) >= abs(d.mean()) - 1e-15).mean()),
            'note': 'Nine observed projects; exact sign-flip test assumes independent, sign-exchangeable project effects'}


def finalize(output):
    protocol = verify(output)
    records = read(output / 'samples.json')
    if len(records) != 500 or [r['position'] for r in records] != list(range(1, 501)):
        raise ValueError('Incomplete final cohort')
    calls = []
    result_hashes = {}
    for record, item in zip(records, protocol['prepared']):
        entry = read(output / item['file'])
        same_sample(record, entry['sample'])
        folder = output / 'cases' / f'{record["position"]:04d}'
        call_paths = sorted(folder.glob('call_*.json'))
        if entry['status'] == 'source_failed':
            if record['status'] != 'failed' or call_paths:
                raise ValueError('Upstream failure was not preserved')
            continue
        inputs = entry['inference']
        contents = '\n\n'.join('FILE ' + p + '\n' + '\n\n'.join(c['text'] for c in inputs['evidence'][p])
                               for p in sorted(inputs['candidates']))
        for index, path in enumerate(call_paths):
            call = read(path)
            calls.append(call)
            wanted = 'BUG REPORT:\n' + inputs['query'] + '\n\nCANDIDATE EVIDENCE:\n' + contents
            if index:
                wanted += '\nPrevious output repeated or omitted a file. Return each path exactly once: ' + json.dumps(sorted(inputs['candidates']))
            if (digest(call['request']) != call['request_sha256'] or call['request']['messages'] !=
                    [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': wanted}]):
                raise ValueError('Actual request differs from frozen label-free input')
            result_hashes[str(path.relative_to(output))] = sha256_file(path)
        if not 1 <= len(call_paths) <= 2:
            raise ValueError('Invalid model call count')
        if record['status'] == 'ok':
            result = checked(output / record['result_file'], record['result_sha256'])
            result_hashes[record['result_file']] = record['result_sha256']
            ranking, head = result['ranking'], len(inputs['candidates'])
            if (len(set(ranking[:head])) != head or set(ranking[:head]) != set(inputs['candidates'])
                    or ranking[head:] != inputs['tail']):
                raise ValueError('Invalid output permutation or tail')
            if json_object(read(call_paths[-1])['response'])['ranked_files'] != ranking[:head]:
                raise ValueError('Ranking differs from model response')
            metrics = ranking_metrics(ranking, entry['ground_truth'], 10)
            if metrics != record['metrics'] or metrics != result['metrics']:
                raise ValueError('Metric recomputation differs')
    controls = read(output / 'controls.json')
    methods = {**controls, 'new_ABC_plus_8B': records}
    groups = {'all500': records, 'previous180': records[:180], 'new320': records[180:]}
    comparison = {group: {name: aggregate_results([r for r in rows if r['position'] in {s['position'] for s in selected}], 10)
                         for name, rows in methods.items()} for group, selected in groups.items()}
    save(output / 'comparison.json', comparison)
    save(output / 'project_summary.json', {repo: {m: aggregate_results([r for r in rows if r['repository'] == repo], 10)
          for m, rows in methods.items()} for repo in sorted({r['repository'] for r in records})})
    stats = analyze({'baseline': controls['new_pool_new_C'], 'plus_8B': records},
                    {'8B_minus_new_ABC': {'plus_8B': 1, 'baseline': -1}}, repetitions=5000)
    save(output / 'paired_statistics.json', stats)
    deltas = values(records, 'average_precision_at_k') - values(controls['new_pool_new_C'], 'average_precision_at_k')
    save(output / 'project_cluster_statistics.json', cluster_sensitivity(records, deltas))
    diagnostics = {'failure_reasons': dict(Counter(r['error'] for r in records if r['status'] != 'ok'))}
    for key in ('top_1', 'top_10'):
        d = values(records, key) - values(controls['new_pool_new_C'], key)
        diagnostics[key] = {'corrected': int((d > 0).sum()), 'broken': int((d < 0).sum())}
    save(output / 'diagnostics.json', diagnostics)
    cost = {'calls': len(calls), 'input_tokens': sum(c.get('input_tokens', 0) for c in calls),
            'output_tokens': sum(c.get('output_tokens', 0) for c in calls),
            'incremental_case_seconds': sum(r['elapsed_seconds'] for r in records),
            'wall_seconds_this_invocation': read(output / 'summary.json')['wall_seconds_this_invocation'],
            'note': 'Fresh 8B stage only; cached AB/C excluded; not end-to-end latency'}
    save(output / 'cost.json', cost)
    with (output / 'comparison.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['cohort', 'method', 'successful', 'MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10'])
        for group, rows in comparison.items():
            for name, row in rows.items():
                m = row['metrics']
                writer.writerow([group, name, row['successful_samples'], m['MAP@10'], m['MRR@10'], m['Top-1'], m['Top-5'], m['Top-10']])
    save(output / 'verification.json', {'status': 'passed', 'selected': 500,
         'successful': sum(r['status'] == 'ok' for r in records), 'result_sha256': result_hashes,
         'checks': ['original fixed500 identity', 'audited baseline/source hashes', 'actual label-free model requests',
                    'response permutation', 'unchanged tail', 'metrics recomputed', 'failures zero in full500']})
    write_report(output)
    save(output / 'status.json', {'status': 'completed', 'processed': 500, 'updated_at': now(),
         'successful': sum(r['status'] == 'ok' for r in records), 'failed': sum(r['status'] != 'ok' for r in records)})


def write_report(output):
    comparisons = read(output / 'comparison.json')
    stats = read(output / 'paired_statistics.json')['contrasts']['8B_minus_new_ABC']['average_precision_at_k']
    cluster = read(output / 'project_cluster_statistics.json')
    cost, diagnostics = read(output / 'cost.json'), read(output / 'diagnostics.json')
    labels = {'new_AB': '新AB初排', 'new_pool_Max': '新AB＋Max C', 'new_pool_new_C': '新AB＋新版C（基线）',
              'new_ABC_plus_8B': '新AB＋新版C＋8B'}
    lines = ['# 新基线后接8B：固定500条实验', '', f'完成时间：{now()}。同一批历史开发500条，9个项目；失败计零。', '']
    for cohort, rows in comparisons.items():
        lines += ['## ' + cohort, '', '| 方法 | 成功/总数 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name, row in rows.items():
            m = row['metrics']
            lines.append(f'| {labels[name]} | {row["successful_samples"]}/{row["selected_samples"]} | '
                         f'{m["MAP@10"]:.6f} | {m["MRR@10"]:.6f} | {m["Top-1"]:.2%} | {m["Top-5"]:.2%} | {m["Top-10"]:.2%} |')
        lines.append('')
    lo, hi = stats['ci95_project_stratified_bootstrap']
    lines += [f'相对新ABC：ΔMAP={stats["delta"]:+.6f}，项目内分层配对95%区间[{lo:+.6f}, {hi:+.6f}]；'
              f'AP胜/平/负={stats["wins"]}/{stats["ties"]}/{stats["losses"]}；六指标Holm校正p={stats["p_holm_all_contrasts_and_metrics"]:.6f}。', '',
              f'按整个项目重采样的95%区间：{cluster["ci95_project_cluster_bootstrap"]}；'
              f'项目符号精确置换p={cluster["p_exact_project_sign_flip"]:.6f}。仅9项目，该检验假设项目独立且零假设下符号可交换。', '',
              f'首位纠正/破坏：{diagnostics["top_1"]}；Top10纠正/破坏：{diagnostics["top_10"]}。', '',
              f'失败原因：{diagnostics["failure_reasons"]}。', '',
              f'8B调用{cost["calls"]}次，输入{cost["input_tokens"]:,}、输出{cost["output_tokens"]:,} tokens；'
              f'新增阶段墙钟{cost["wall_seconds_this_invocation"]/60:.2f}分钟。', '',
              '固定Qwen3-8B BF16、F16 KV、单GPU1、两个24K槽、温度0、关闭thinking、2048输出tokens，最多一次排列纠正。输入及纠错请求均完整容纳。', '',
              '只重排新ABC前十、使用相同混合选块；候选按字母序展示，不输入C顺序或分数。由于新版C保持Max C前十集合，8B输入也等于该候选集合下Max C后接8B；本实验不能证明新版C前十内的次序对8B有额外贡献。', '',
              '8B读取完整原报告，而既有C使用其冻结的短查询；这是新增实际流程的收益，未单独分离完整报告和模型规模的作用。', '',
              '成功样本Top10集合不变，输出失败可能降低整体Top10。所有500条均已用于历史开发，不是新盲测；没有据本轮结果重新选参。', '',
              '准备阶段复用已审计AB/C排名及源码；全部可用报告执行新8B推理。耗时只覆盖新增8B阶段，不代表端到端耗时。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def serve_and_run(output):
    cfg = verify(output)['config']
    settings = cfg['generator']
    if settings['server_slots'] not in (1, 2):
        raise ValueError('This runner supports one GPU and at most two request slots')
    port = urlparse(settings['inference_endpoint']).port
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', port))
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    free = {int(a): int(b) for a, b in (line.split(',') for line in memory.splitlines())}
    if free[cfg['physical_gpu']] < cfg['minimum_free_mib']:
        raise RuntimeError('Insufficient free GPU memory')
    manifest = read(ROOT / settings['server_manifest'])
    binary = ROOT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
    if sha256_file(binary) != manifest['server_sha256']:
        raise ValueError('Model server build differs from audited manifest')
    command = [str(binary), '-m', manifest['gguf_path'], '--alias', 'blagent-qwen3-8b-bf16',
               '--host', '127.0.0.1', '--port', str(port), '-c', str(settings['max_context_tokens'] * settings['server_slots']),
               '-np', str(settings['server_slots']), '-ngl', '99', '-b', '512', '-ub', '128', '-fa', 'off',
               '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--cont-batching',
               '--no-context-shift', '--cache-ram', '256', '-t', '6']
    with (output / 'server.log').open('a') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(cfg['physical_gpu'])},
                                stdout=log, stderr=subprocess.STDOUT)
        save(output / 'server_process.json', {'pid': proc.pid, 'controller_pid': os.getpid(), 'command': command,
                                              'physical_gpu': cfg['physical_gpu'], 'started_at': now()})
        try:
            save(output / 'status.json', {'status': 'loading_model', 'updated_at': now()})
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError('Model server exited during loading')
                try:
                    request_json(settings['inference_endpoint'], '/health', timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('Model server startup timeout')
            run(output)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            save(output / 'server_release.json', {'released': True, 'pid': proc.pid, 'returncode': proc.returncode, 'updated_at': now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--output', type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare', action='store_true')
    actions.add_argument('--run', action='store_true')
    actions.add_argument('--serve-and-run', action='store_true')
    actions.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    output = (args.output or ROOT / read(args.config)['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.prepare:
                prepare(output, args.config.resolve())
            elif args.serve_and_run:
                serve_and_run(output)
            elif args.finalize:
                finalize(output)
            else:
                run(output)
        except BaseException:
            save(output / 'error.json', {'traceback': traceback.format_exc(), 'updated_at': now()})
            save(output / 'status.json', {'status': 'error', 'updated_at': now()})
            raise
