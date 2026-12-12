"""Extend audited Astra100 to the original500 and export teacher supervision."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import fcntl
import json
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from run_astra_dev100 import IDENTITY, PROMPT, checked, read, save, now
from bug_localization.batch import aggregate_results
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.paired_statistics import analyze
from bug_localization.responses_reranking import ConfiguredResponsesClient, APITransportError, ranking_payload, validate_ranking
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/astra_teacher500_20261128.json'


def payload_for(entry, cfg, attempt=0):
    v = entry['inference']
    return ranking_payload(PROMPT, v['query'], v['candidates'], v['evidence'], cfg['model'],
                           cfg['reasoning_effort'], cfg['max_output_tokens'], cfg['stream'], repair=attempt > 0)


def same_identity(a, b):
    if any(a[k] != b[k] for k in IDENTITY):
        raise ValueError('Report identity mismatch')


def verify(out):
    p = read(out / 'protocol.json')
    for path, checksum in p['files_sha256'].items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError('Frozen input changed: ' + path)
    for entry in p['prepared']:
        checked(out / entry['file'], entry['sha256'])
    return p


def prepare(out):
    cfg = read(CONFIG)
    source, pilot = ROOT / cfg['source_8b'], ROOT / cfg['source_astra100']
    sa, pa = read(source / 'independent_audit.json'), read(pilot / 'independent_audit.json')
    if sa['status'] != 'passed' or pa['status'] != 'passed':
        raise ValueError('Sources require passed audits')
    sp = checked(source / 'protocol.json', sa['protocol_sha256'])
    pp = checked(pilot / 'protocol.json', pa['protocol_sha256'])
    old = checked(source / 'samples.json', sa['samples_sha256'])
    cached = {r['position']: r for r in checked(pilot / 'samples.json', pa['samples_sha256'])}
    cached_inputs = {r['position']: r for r in pp['prepared']}
    for key in ('model', 'reasoning_effort', 'max_output_tokens', 'max_model_calls_per_report', 'stream', 'store', 'head'):
        if cfg[key] != pp['config'][key]:
            raise ValueError('Astra setting changed from the100 pilot: ' + key)
    client = ConfiguredResponsesClient()
    if any(client.identity[k] != pp['provider'][k] for k in ('provider_name', 'base_url', 'wire_api', 'is_openai_direct')):
        raise ValueError('Configured provider route changed')
    baselines = read(source / 'controls.json')['new_pool_new_C']
    if len(old) != 500 or len(cached) != 100:
        raise ValueError('Unexpected source cohort size')
    control_orders = []
    entries, seeded = [], []
    copied_hashes = {}
    for item, old_record, baseline in zip(sp['prepared'], old, baselines, strict=True):
        src_path = source / item['file']
        src = checked(src_path, item['sha256'])
        meta = src['sample']
        same_identity(meta, old_record)
        same_identity(meta, baseline)
        pos = meta['position']
        entry = {**src, 'source_file': str(src_path.resolve()), 'source_file_sha256': item['sha256'],
                 'reused_pilot': pos in cached}
        order8b = []
        if old_record['status'] == 'ok':
            old_result = checked(source / old_record['result_file'], old_record['result_sha256'])
            order8b = old_result['ranking']
        orders = {'Qwen3_8B': order8b, 'new_ABC': []}
        if src['status'] == 'ready':
            orders['new_ABC'] = src['inference']['candidates'] + src['inference']['tail']
            if ranking_metrics(orders['new_ABC'], src['ground_truth'], 10) != baseline['metrics']:
                raise ValueError('Baseline source metrics differ')
        elif pos != 308:
            raise ValueError('Unexpected source failure')
        entry['control_orders'] = orders
        dest = out / 'prepared' / f'{pos:04d}.json'
        if dest.exists() and read(dest) != entry:
            raise ValueError('Prepared500 inputs changed')
        save(dest, entry)
        prepared_sha = sha256_file(dest)
        entries.append({'position': pos, 'file': str(dest.relative_to(out)), 'sha256': prepared_sha,
                        'source_status': src['status'], 'reused_pilot': pos in cached})
        case = out / 'cases' / f'{pos:04d}'
        if pos in cached:
            c = cached[pos]
            same_identity(c, meta)
            prior_input = checked(pilot / cached_inputs[pos]['file'], cached_inputs[pos]['sha256'])
            if prior_input['inference'] != src['inference'] or prior_input['ground_truth'] != src['ground_truth']:
                raise ValueError('Cannot reuse a different report/code input')
            prior_case = pilot / 'cases' / f'{pos:04d}'
            case.mkdir(parents=True, exist_ok=True)
            for index, path in enumerate(sorted(prior_case.glob('call_*.json'))):
                rel = str(path.relative_to(pilot))
                call = checked(path, pa['result_sha256'][rel])
                if call['request'] != payload_for(entry, cfg, index) or call['request_sha256'] != digest(call['request']):
                    raise ValueError('Cached API request differs from required teacher request')
                target = case / path.name
                if target.exists() and sha256_file(target) != sha256_file(path):
                    raise ValueError('Cached response collision')
                shutil.copy2(path, target)
                copied_hashes[str(target.relative_to(out))] = sha256_file(path)
            if c['status'] != 'ok':
                raise ValueError('The audited100 pilot was expected to have100 valid results')
            result_path = pilot / c['result_file']
            result = checked(result_path, c['result_sha256'])
            validate_ranking(read(sorted(case.glob('call_*.json'))[-1])['response'], src['inference']['candidates'], cfg['model'])
            shutil.copy2(result_path, case / 'result.json')
            copied_hashes[str((case / 'result.json').relative_to(out))] = c['result_sha256']
            record = {**meta, 'status': 'ok', 'prepared_sha256': prepared_sha, 'generation_source': 'reused_pilot100',
                      'metrics': result['metrics'], 'missing_gold': src['missing_gold'],
                      'result_file': str((case / 'result.json').relative_to(out)), 'result_sha256': c['result_sha256'],
                      'elapsed_seconds': c['elapsed_seconds'], 'incremental_seconds': 0.,
                      'cache_origin': str((prior_case / 'record.json').resolve()),
                      'cache_origin_sha256': sha256_file(prior_case / 'record.json')}
            save(case / 'record.json', record)
            seeded.append(record)
        elif src['status'] != 'ready':
            record = {**meta, 'status': 'failed', 'prepared_sha256': prepared_sha, 'generation_source': 'upstream_failure',
                      'error_type': 'SourceDependencyFailure', 'error': src['error'], 'elapsed_seconds': 0., 'incremental_seconds': 0.}
            save(case / 'record.json', record)
            seeded.append(record)
    controls = {'new_ABC': baselines, 'Qwen3_8B': old}
    save(out / 'controls.json', controls)
    save(out / 'selection.json', read(source / 'selection.json'))
    files = [CONFIG, Path(__file__), ROOT / 'src/bug_localization/responses_reranking.py',
             Path(__file__).with_name('run_astra_dev100.py'), Path(__file__).with_name('pilot_c3_joint.py'),
             source / 'protocol.json', source / 'samples.json', source / 'independent_audit.json', source / 'controls.json',
             pilot / 'protocol.json', pilot / 'samples.json', pilot / 'independent_audit.json', pilot / 'cost.json',
             ROOT / cfg['source_splits'] / 'data/train.json', ROOT / cfg['source_splits'] / 'data/validation.json',
             ROOT / cfg['source_splits'] / 'protocol.json', out / 'controls.json', out / 'selection.json',
             *[ROOT / 'src/bug_localization' / (n + '.py') for n in ('batch', 'bm25', 'embeddings', 'paired_statistics', 'snapshot')]]
    protocol = {'config': cfg, 'provider': pp['provider'], 'prompt': PROMPT, 'prepared': entries,
                'reused_positions': sorted(cached), 'source_failure_positions': [308],
                'copied_artifact_sha256': copied_hashes,
                'files_sha256': {str(p.resolve()): sha256_file(p) for p in files},
                'created_at': now(), 'scope': 'Original observed500; teacher-data creation only. Same request bodies as pilot100; new concurrency affects scheduling only.'}
    if (out / 'protocol.json').exists():
        raise FileExistsError('Prepared protocol already exists; run or resume it without re-preparing')
    save(out / 'protocol.json', protocol)
    seeded.sort(key=lambda r: r['position'])
    save(out / 'samples.json', seeded)
    save(out / 'summary.json', aggregate_results(seeded, 10, 500))
    save(out / 'status.json', {'stage': 'prepared', 'processed': len(seeded), 'selected': 500,
         'reused': 100, 'upstream_failed': 1, 'pending_API_reports': 399, 'updated_at': now()})
    print('Prepared500:100 exact cached responses,399 new API reports,1 retained source failure.', flush=True)


class ConcurrencyGate:
    def __init__(self, limit):
        self.limit, self.active = limit, 0
        self.condition = threading.Condition()

    def __enter__(self):
        with self.condition:
            self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1

    def __exit__(self, *args):
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def reduce(self, limit):
        with self.condition:
            self.limit = min(self.limit, limit)
            self.condition.notify_all()


def run(out):
    protocol = verify(out)
    cfg = protocol['config']
    client = ConfiguredResponsesClient()
    if any(client.identity[k] != protocol['provider'][k] for k in ('provider_name', 'base_url', 'wire_api', 'is_openai_direct')):
        raise ValueError('Provider route changed')
    gate = ConcurrencyGate(cfg['concurrency'])
    records, pending = [], []
    for item in protocol['prepared']:
        path = out / 'cases' / f"{item['position']:04d}" / 'record.json'
        if path.exists():
            record = read(path)
            if record['prepared_sha256'] != item['sha256']:
                raise ValueError('Checkpoint input changed')
            if record['status'] == 'ok':
                checked(out / record['result_file'], record['result_sha256'])
            records.append(record)
        else:
            pending.append(item)
    def work(item):
        entry = checked(out / item['file'], item['sha256'])
        meta = entry['sample']
        case = out / 'cases' / f"{meta['position']:04d}"
        case.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        record = {**meta, 'prepared_sha256': item['sha256'], 'generation_source': 'new_API'}
        for model_attempt in range(cfg['max_model_calls_per_report']):
            payload = payload_for(entry, cfg, model_attempt)
            path = case / f'call_{model_attempt+1:03d}.json'
            call = read(path) if path.exists() else None
            if call:
                if call['request'] != payload or call['request_sha256'] != digest(payload):
                    raise ValueError('Saved call inputs changed')
                if call['status'] not in ('validated', 'response_received', 'model_failure'):
                    raise APITransportError('Interrupted call needs explicit recovery before resuming')
                response = call['response']
            else:
                for transport_attempt in range(1, cfg['max_transport_attempts']+1):
                    call = {'request': payload, 'request_sha256': digest(payload), 'status': 'sending', 'started_at': now(),
                            'transport_attempt': transport_attempt}
                    save(path, call)
                    try:
                        with gate:
                            response, transport = client.complete(payload, cfg['request_timeout_seconds'])
                    except APITransportError as exc:
                        call.update(status='transport_error', error=client.redact(exc), http_status=exc.status, finished_at=now())
                        save(path, call)
                        save(case / 'transport_errors' / f'{model_attempt+1:03d}_{transport_attempt:02d}.json', call)
                        if exc.status == 429:
                            gate.reduce(cfg['rate_limit_fallback_concurrency'])
                        if exc.status not in (429, 500, 502, 503, 504) or transport_attempt == cfg['max_transport_attempts']:
                            raise
                        time.sleep(5*transport_attempt)
                        continue
                    call.update(status='response_received', response=response, transport=transport, usage=response.get('usage', {}),
                                returned_model=response.get('model'), finished_at=now())
                    save(path, call)
                    break
            if response.get('error'):
                raise APITransportError('Provider error: ' + client.redact(json.dumps(response['error']))[:2000])
            effort = (response.get('reasoning') or {}).get('effort')
            if effort is not None and effort != cfg['reasoning_effort']:
                raise RuntimeError('Provider changed reasoning effort')
            if response.get('max_output_tokens') is not None and response['max_output_tokens'] != cfg['max_output_tokens']:
                raise RuntimeError('Provider changed output budget')
            try:
                head, reasoning = validate_ranking(response, entry['inference']['candidates'], cfg['model'])
            except ValueError as exc:
                call.update(status='model_failure', validation_error=str(exc))
                save(path, call)
                if 'exact candidate permutation' in str(exc) and model_attempt+1 < cfg['max_model_calls_per_report']:
                    continue
                record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                break
            call['status'] = 'validated'
            save(path, call)
            ranking = head + entry['inference']['tail']
            result = {'ranking': ranking, 'reasoning': reasoning, 'ground_truth': entry['ground_truth'],
                      'metrics': ranking_metrics(ranking, entry['ground_truth'], 10),
                      'returned_model': response['model'], 'response_id': response.get('id'), 'model_calls': model_attempt+1}
            save(case / 'result.json', result)
            record.update(status='ok', metrics=result['metrics'], missing_gold=entry['missing_gold'],
                          result_file=str((case / 'result.json').relative_to(out)), result_sha256=sha256_file(case / 'result.json'))
            break
        record['elapsed_seconds'] = record['incremental_seconds'] = time.monotonic()-started
        save(case / 'record.json', record)
        return record
    started = time.monotonic()
    items = iter(pending)
    with ThreadPoolExecutor(max_workers=cfg['concurrency']) as pool:
        active = set()
        for _ in range(cfg['concurrency']):
            item = next(items, None)
            if item is not None:
                active.add(pool.submit(work, item))
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    records.append(future.result())
                except BaseException as exc:
                    for f in active:
                        f.cancel()
                    save(out / 'status.json', {'stage': 'stopped_on_infrastructure_or_integrity_error',
                         'processed': len(records), 'error': client.redact(exc), 'updated_at': now()})
                    raise
                records.sort(key=lambda r: r['position'])
                summary = aggregate_results(records, 10, 500)
                summary['incremental_wall_seconds_this_invocation'] = time.monotonic()-started
                save(out / 'samples.json', records)
                save(out / 'summary.json', summary)
                save(out / 'status.json', {'stage': 'running', 'processed': len(records), 'selected': 500,
                     'successful': summary['successful_samples'], 'failed': summary['failed_samples'],
                     'reused': 100, 'new_completed': sum(r['generation_source'] == 'new_API' for r in records),
                     'active_API_limit': gate.limit, 'updated_at': now()})
                print(f"{len(records)}/500 successful={summary['successful_samples']} failed={summary['failed_samples']} cached=100", flush=True)
                item = next(items, None)
                if item is not None:
                    active.add(pool.submit(work, item))
    finalize(out)


def finalize(out):
    protocol = verify(out)
    records = read(out / 'samples.json')
    if len(records) != 500 or [r['position'] for r in records] != list(range(1, 501)):
        raise ValueError('Teacher500 is incomplete')
    methods = {**read(out / 'controls.json'), 'Astra': records}
    reused = set(protocol['reused_positions'])
    groups = {'all500': set(range(1, 501)), 'reused100': reused, 'additional400': set(range(1, 501))-reused}
    save(out / 'comparison.json', {g: {m: aggregate_results([r for r in rows if r['position'] in positions], 10)
         for m, rows in methods.items()} for g, positions in groups.items()})
    save(out / 'project_summary.json', {p: {m: aggregate_results([r for r in rows if r['repository'] == p], 10)
         for m, rows in methods.items()} for p in sorted({r['repository'] for r in records})})
    stats = analyze(methods, {'Astra_minus_new_ABC': {'Astra': 1, 'new_ABC': -1},
                             'Astra_minus_Qwen3_8B': {'Astra': 1, 'Qwen3_8B': -1}}, repetitions=5000)
    primary = [v[k] for v in stats['contrasts'].values() for k in ('average_precision_at_k', 'top_1')]
    previous = 0.
    for i, v in enumerate(sorted(primary, key=lambda x: x['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (4-i)*v['p_two_sided_paired_randomization']))
        v['p_holm_four_primary_tests'] = previous
    save(out / 'paired_statistics.json', stats)
    cost = {}
    rates = protocol['config']['official_price_reference_usd_per_million']
    for name, positions in [('all', set(range(1, 501))), ('reused', reused), ('new', set(range(1, 501))-reused)]:
        calls = [read(p) for p in sorted((out / 'cases').glob('*/call_*.json')) if int(p.parent.name) in positions]
        u = {'calls': len(calls), 'input_tokens': sum(c.get('usage', {}).get('input_tokens', 0) for c in calls),
             'cached_input_tokens': sum(c.get('usage', {}).get('input_tokens_details', {}).get('cached_tokens', 0) for c in calls),
             'output_tokens': sum(c.get('usage', {}).get('output_tokens', 0) for c in calls),
             'reasoning_tokens': sum(c.get('usage', {}).get('output_tokens_details', {}).get('reasoning_tokens', 0) for c in calls)}
        u['official_price_reference_usd'] = ((u['input_tokens']-u['cached_input_tokens'])*rates['input']+
            u['cached_input_tokens']*rates['cached_input']+u['output_tokens']*rates['output'])/1e6
        cost[name] = u
    cost.update(provider_invoice_amount=None, billing_note=protocol['config']['billing_note'],
                transport_errors=len(list((out / 'cases').glob('*/transport_errors/*.json'))),
                incremental_wall_seconds=read(out / 'summary.json')['incremental_wall_seconds_this_invocation'])
    save(out / 'cost.json', cost)
    save(out / 'status.json', {'stage': 'inference_completed_pending_export_audit', 'processed': 500,
         'successful': sum(r['status'] == 'ok' for r in records), 'failed': sum(r['status'] != 'ok' for r in records),
         'updated_at': now()})
    print('Teacher500 inference complete; export and independent audit pending.', flush=True)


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
