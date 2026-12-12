"""Paired100-report Astra head reranking through the existing configured API."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis')]
from pilot_c3_joint import PROMPT
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.paired_statistics import analyze
from bug_localization.responses_reranking import ConfiguredResponsesClient, APITransportError, ranking_payload, validate_ranking
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/astra_dev100_20261128.json'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def checked(path, expected):
    if sha256_file(path) != expected:
        raise ValueError('Source checksum changed: ' + str(path))
    return read(path)


def select_reports(rows, n, seed):
    counts = Counter(r['repository'] for r in rows)
    quota = {p: n*count/len(rows) for p, count in counts.items()}
    allocated = {p: math.floor(v) for p, v in quota.items()}
    for p in sorted(counts, key=lambda p: (-(quota[p] - allocated[p]), p))[:n-sum(allocated.values())]:
        allocated[p] += 1
    selected = []
    for repo in sorted(counts):
        group = [r for r in rows if r['repository'] == repo]
        group.sort(key=lambda r: digest([seed, *[r[k] for k in IDENTITY[1:]]]))
        selected += group[:allocated[repo]]
    selected.sort(key=lambda r: r['position'])
    if len(selected) != n or len({r['dataset_row'] for r in selected}) != n:
        raise ValueError('Invalid pilot selection')
    return selected, allocated


def head_order(paths, scores, base, weight):
    def normalized(values):
        lo, hi = min(values), max(values)
        return [(v-lo)/(hi-lo) if hi > lo else 0. for v in values]
    a, b = normalized(base), normalized(scores)
    if weight == 0:
        return list(paths)
    return [paths[i] for i in sorted(range(len(paths)), key=lambda i: (-(1-weight)*a[i]-weight*b[i], i))]


def prepare(out):
    cfg = read(CONFIG)
    previous, student = ROOT / cfg['source_8b'], ROOT / cfg['source_student']
    audit = read(previous / 'independent_audit.json')
    if audit['status'] != 'passed':
        raise ValueError('8B source audit is not passed')
    old_protocol = checked(previous / 'protocol.json', audit['protocol_sha256'])
    old_records = checked(previous / 'samples.json', audit['samples_sha256'])
    old_records = {r['position']: r for r in old_records}
    old_prepared = {r['position']: r for r in old_protocol['prepared']}
    baselines = {r['position']: r for r in read(previous / 'controls.json')['new_pool_new_C']}
    development = read(student / 'data/validation.json')
    selected, allocation = select_reports(development, cfg['selected'], cfg['selection_seed'])
    locked = read(student / 'selection_locked.json')
    opt_path = Path(locked['optimization']['prediction_file'])
    optimized = checked(opt_path, locked['optimization']['prediction_sha256'])
    students = {r['position']: r for r in optimized['records']}
    provider = ConfiguredResponsesClient()
    if provider.identity['configured_model'] != cfg['model']:
        raise ValueError('Current configured model differs from requested Astra model')
    probe = out / 'connection_probe/response.json'
    if not probe.exists() or read(probe).get('model') != cfg['model'] or read(probe).get('status') != 'completed':
        raise ValueError('Require a successful exact-model connection probe')
    entries, controls = [], {'new_ABC': [], 'Qwen3_8B': [], 'student_06B': []}
    for pilot_position, row in enumerate(selected, 1):
        pos = row['position']
        source_path = previous / old_prepared[pos]['file']
        source = checked(source_path, old_prepared[pos]['sha256'])
        for key in IDENTITY:
            if row[key] != source['sample'][key] or row[key] != baselines[pos][key] or row[key] != old_records[pos][key]:
                raise ValueError('Unpaired report identity')
        if source['status'] != 'ready' or not row['upstream_ok']:
            raise ValueError('This fixed development pool unexpectedly contains an upstream failure')
        if source['inference']['candidates'] != row['head'] or source['inference']['tail'] != row['tail']:
            raise ValueError('Student/teacher candidate pools differ')
        for path, checksum in source['source_sha256'].items():
            if sha256_file(Path(path)) != checksum:
                raise ValueError('Audited candidate source changed')
        gold = source['ground_truth']
        if set(gold) != set(row['gold']):
            raise ValueError('Labels differ across controls')
        inp = source['inference']
        baseline_order = inp['candidates'] + inp['tail']
        if ranking_metrics(baseline_order, gold, 10) != baselines[pos]['metrics']:
            raise ValueError('Baseline metrics do not reproduce')
        sr = students[pos]
        weight = locked['selected']['weight']
        small_order = head_order(row['head'], sr['scores'], row['baseline_scores'], weight) + row['tail']
        small_metrics = ranking_metrics(small_order, gold, 10)
        if small_metrics != sr['metrics'][str(weight)]:
            raise ValueError('Student metrics do not reproduce')
        large = old_records[pos]
        large_order = []
        if large['status'] == 'ok':
            result = checked(previous / large['result_file'], large['result_sha256'])
            large_order = result['ranking']
            if ranking_metrics(large_order, gold, 10) != large['metrics']:
                raise ValueError('8B metrics do not reproduce')
        meta = {k: row[k] for k in IDENTITY}
        meta['pilot_position'] = pilot_position
        prepared = {'sample': meta, 'inference': inp, 'ground_truth': gold, 'missing_gold': source['missing_gold'],
                    'source_file': str(source_path.resolve()), 'source_sha256': sha256_file(source_path),
                    'control_orders': {'new_ABC': baseline_order, 'Qwen3_8B': large_order, 'student_06B': small_order}}
        path = out / 'prepared' / f'{pos:04d}.json'
        if path.exists() and read(path) != prepared:
            raise ValueError('Prepared pilot inputs changed')
        save(path, prepared)
        entries.append({'position': pos, 'file': str(path.relative_to(out)), 'sha256': sha256_file(path)})
        controls['new_ABC'].append({**meta, 'status': 'ok', 'metrics': baselines[pos]['metrics'], 'missing_gold': source['missing_gold']})
        controls['student_06B'].append({**meta, 'status': 'ok', 'metrics': small_metrics, 'missing_gold': source['missing_gold']})
        controls['Qwen3_8B'].append({**large, 'pilot_position': pilot_position})
    save(out / 'selection.json', {'seed': cfg['selection_seed'], 'allocation': allocation,
                                'samples': [{k: r[k] for k in IDENTITY} for r in selected]})
    save(out / 'controls.json', controls)
    files = [CONFIG, Path(__file__), ROOT / 'src/bug_localization/responses_reranking.py',
             Path(__file__).with_name('pilot_c3_joint.py'), previous / 'protocol.json', previous / 'samples.json',
             previous / 'independent_audit.json', previous / 'controls.json', student / 'data/validation.json',
             student / 'selection_locked.json', opt_path, out / 'selection.json', out / 'controls.json', probe,
             *[ROOT / 'src/bug_localization' / (n + '.py') for n in ('batch', 'bm25', 'embeddings', 'paired_statistics', 'snapshot')]]
    protocol = {'config': cfg, 'provider': provider.identity, 'prompt': PROMPT, 'prepared': entries,
                'files_sha256': {str(p.resolve()): sha256_file(p) for p in files},
                'scope': 'Previously observed development100 from the167 student-development pool. Teacher-selection pilot, not a blind test. Student reference was selected on that development pool.',
                'model_identity_limit': 'The gateway model field is recorded and checked; underlying hosted weights are not independently verifiable.',
                'comparison_limit': 'Identical candidate/code/report input, but Astra uses high reasoning and8192 output tokens;8B had disabled thinking and2048 output tokens. This compares complete reranking setups.'}
    if (out / 'protocol.json').exists() and read(out / 'protocol.json') != protocol:
        raise ValueError('Frozen pilot protocol changed')
    save(out / 'protocol.json', protocol)
    save(out / 'status.json', {'stage': 'prepared', 'selected': 100, 'allocation': allocation, 'updated_at': now()})
    print({'prepared': 100, 'allocation': allocation, 'model': cfg['model'],
           'controls': {k: aggregate_results(v, 10)['metrics'] for k, v in controls.items()}}, flush=True)


def verify(out):
    p = read(out / 'protocol.json')
    for name, checksum in p['files_sha256'].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError('Frozen pilot file changed: ' + name)
    for item in p['prepared']:
        checked(out / item['file'], item['sha256'])
    return p


def run(out):
    protocol = verify(out)
    cfg = protocol['config']
    client = ConfiguredResponsesClient()
    routing_keys = ('provider_name', 'base_url', 'wire_api', 'is_openai_direct')
    if any(client.identity[k] != protocol['provider'][k] for k in routing_keys):
        raise ValueError('Configured provider identity changed')
    def work(item):
        entry = checked(out / item['file'], item['sha256'])
        sample, inputs = entry['sample'], entry['inference']
        folder = out / 'cases' / f"{sample['position']:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder / 'record.json'
        if record_path.exists():
            row = read(record_path)
            if row['prepared_sha256'] != item['sha256']:
                raise ValueError('Checkpoint input identity changed')
            if row['status'] == 'ok':
                checked(out / row['result_file'], row['result_sha256'])
            return row
        start = time.monotonic()
        record = {**sample, 'prepared_sha256': item['sha256']}
        for attempt in range(cfg['max_model_calls_per_report']):
            payload = ranking_payload(PROMPT, inputs['query'], inputs['candidates'], inputs['evidence'], cfg['model'],
                                      cfg['reasoning_effort'], cfg['max_output_tokens'], cfg['stream'], repair=attempt > 0)
            path = folder / f'call_{attempt+1:03d}.json'
            if path.exists():
                call = read(path)
                if call['request'] != payload or call['request_sha256'] != digest(payload):
                    raise ValueError('Saved API request differs from frozen input')
                if call['status'] not in ('response_received', 'validated', 'model_failure'):
                    raise APITransportError('Prior interrupted/transport call requires explicit recovery before resuming')
                response = call['response']
            else:
                call = {'request': payload, 'request_sha256': digest(payload), 'status': 'sending', 'started_at': now()}
                save(path, call)
                try:
                    response, transport = client.complete(payload, cfg['request_timeout_seconds'])
                except APITransportError as exc:
                    call.update(status='transport_error', error=client.redact(exc), http_status=exc.status, finished_at=now())
                    save(path, call)
                    raise
                call.update(status='response_received', response=response, transport=transport,
                            usage=response.get('usage', {}), returned_model=response.get('model'), finished_at=now())
                save(path, call)
            if response.get('error'):
                message = client.redact(json.dumps(response['error'], ensure_ascii=False))[:2000]
                call.update(status='transport_error', error=message)
                save(path, call)
                raise APITransportError('Provider response error: ' + message)
            reported_effort = (response.get('reasoning') or {}).get('effort')
            if reported_effort is not None and reported_effort != cfg['reasoning_effort']:
                raise RuntimeError('Provider returned a different reasoning effort')
            if response.get('max_output_tokens') is not None and response['max_output_tokens'] != cfg['max_output_tokens']:
                raise RuntimeError('Provider returned a different output budget')
            try:
                head, reasoning = validate_ranking(response, inputs['candidates'], cfg['model'])
            except ValueError as exc:
                call.update(status='model_failure', validation_error=str(exc))
                save(path, call)
                if 'exact candidate permutation' in str(exc) and attempt + 1 < cfg['max_model_calls_per_report']:
                    continue
                record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                break
            call['status'] = 'validated'
            save(path, call)
            ranking = head + inputs['tail']
            result = {'ranking': ranking, 'reasoning': reasoning, 'ground_truth': entry['ground_truth'],
                      'metrics': ranking_metrics(ranking, entry['ground_truth'], 10),
                      'returned_model': response['model'], 'response_id': response.get('id'), 'model_calls': attempt + 1}
            save(folder / 'result.json', result)
            record.update(status='ok', metrics=result['metrics'], missing_gold=entry['missing_gold'],
                          result_file=str((folder / 'result.json').relative_to(out)), result_sha256=sha256_file(folder / 'result.json'))
            break
        record['elapsed_seconds'] = time.monotonic() - start
        save(record_path, record)
        return record
    items = iter(protocol['prepared'])
    records = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=cfg['concurrency']) as pool:
        active = {pool.submit(work, next(items)) for _ in range(cfg['concurrency'])}
        while active:
            finished, active = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                try:
                    record = future.result()
                except BaseException as exc:
                    for pending in active:
                        pending.cancel()
                    save(out / 'status.json', {'stage': 'stopped_on_infrastructure_or_integrity_error',
                         'processed': len(records), 'error': client.redact(exc), 'updated_at': now()})
                    raise
                records.append(record)
                records.sort(key=lambda r: r['position'])
                summary = aggregate_results(records, 10, cfg['selected'])
                summary['wall_seconds_this_invocation'] = time.monotonic() - started
                save(out / 'samples.json', records)
                save(out / 'summary.json', summary)
                save(out / 'status.json', {'stage': 'running', 'processed': len(records), 'selected': cfg['selected'],
                     'successful': summary['successful_samples'], 'failed': summary['failed_samples'],
                     'wall_seconds_this_invocation': summary['wall_seconds_this_invocation'], 'updated_at': now()})
                print(f"{len(records)}/100 successful={summary['successful_samples']} failed={summary['failed_samples']}", flush=True)
                item = next(items, None)
                if item is not None:
                    active.add(pool.submit(work, item))
    finalize(out)


def finalize(out):
    protocol = verify(out)
    records = read(out / 'samples.json')
    if len(records) != 100 or [r['position'] for r in records] != [r['position'] for r in protocol['prepared']]:
        raise ValueError('Incomplete100-report result')
    methods = {**read(out / 'controls.json'), 'Astra': records}
    comparison = {name: aggregate_results(rows, 10) for name, rows in methods.items()}
    save(out / 'comparison.json', comparison)
    save(out / 'project_summary.json', {p: {m: aggregate_results([r for r in rows if r['repository'] == p], 10)
         for m, rows in methods.items()} for p in sorted({r['repository'] for r in records})})
    stats = analyze(methods, {'Astra_minus_new_ABC': {'Astra': 1, 'new_ABC': -1},
                             'Astra_minus_Qwen3_8B': {'Astra': 1, 'Qwen3_8B': -1}}, repetitions=5000)
    primary = [values[key] for values in stats['contrasts'].values() for key in ('average_precision_at_k', 'top_1')]
    previous = 0.
    for i, item in enumerate(sorted(primary, key=lambda x: x['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (len(primary)-i)*item['p_two_sided_paired_randomization']))
        item['p_holm_four_primary_tests'] = previous
    save(out / 'paired_statistics.json', stats)
    calls = [read(path) for path in sorted((out / 'cases').glob('*/call_*.json'))]
    usage = {'input_tokens': sum(c.get('usage', {}).get('input_tokens', 0) for c in calls),
             'cached_input_tokens': sum(c.get('usage', {}).get('input_tokens_details', {}).get('cached_tokens', 0) for c in calls),
             'output_tokens': sum(c.get('usage', {}).get('output_tokens', 0) for c in calls),
             'reasoning_tokens': sum(c.get('usage', {}).get('output_tokens_details', {}).get('reasoning_tokens', 0) for c in calls)}
    rates = protocol['config']['official_price_reference_usd_per_million']
    reference_cost = ((usage['input_tokens']-usage['cached_input_tokens'])*rates['input']+
                      usage['cached_input_tokens']*rates['cached_input']+usage['output_tokens']*rates['output'])/1e6
    cost = {'calls': len(calls), **usage, 'provider_invoice_amount': None,
            'official_standard_price_reference_usd': reference_cost, 'reference_rates': rates,
            'billing_note': protocol['config']['billing_note'],
            'case_seconds': sum(r['elapsed_seconds'] for r in records),
            'api_call_seconds': sum(c.get('transport', {}).get('elapsed_seconds', 0.) for c in calls),
            'wall_seconds_this_invocation': read(out / 'summary.json')['wall_seconds_this_invocation'],
            'returned_model_ids': dict(Counter(c.get('returned_model') for c in calls)),
            'scope': 'Fresh API head reranking only; source retrieval and student/8B predictions cached. The tiny connection probe is separate.'}
    save(out / 'cost.json', cost)
    save(out / 'status.json', {'stage': 'inference_completed_pending_audit', 'processed': 100,
         'successful': sum(r['status'] == 'ok' for r in records), 'failed': sum(r['status'] != 'ok' for r in records), 'updated_at': now()})
    print('All100 inference results complete; audit required.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'finalize'))
    parser.add_argument('--output', type=Path, default=ROOT / read(CONFIG)['output'])
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'prepare': prepare, 'run': run, 'finalize': finalize}[args.action](out)
