"""Collect independent teacher scores for a frozen pilot; no labels are read."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.pointwise_teacher import (
    PROMPT, TeacherIdentityError, digest, payload_for, transport_retryable, validate)
from bug_localization.responses_reranking import APITransportError, ConfiguredResponsesClient
from bug_localization.snapshot import sha256_file

DEFAULT_OUT = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'
MAX_RETRIES = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@contextmanager
def exclusive(out):
    with (out / '.teacher_collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def unchanged(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen teacher input or provider changed: ' + str(path))
    else:
        save(path, value)


def verify_protocol(protocol, out, provider):
    for name, expected in protocol.get('files_sha256', {}).items():
        path = Path(name)
        if not path.is_absolute():
            path = (out / path) if (out / path).is_file() else ROOT / path
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError('Frozen protocol file differs: ' + str(path))
    route = protocol.get('provider', {})
    for k in ('provider_name', 'base_url', 'wire_api', 'is_openai_direct'):
        if k in route and route[k] != provider.get(k):
            raise ValueError('Configured teacher provider differs from protocol: ' + k)


def inventory(out, rows, cfg):
    jobs = []
    seen = set()
    for row in rows:
        pos = row['position']
        if type(pos) is not int or pos < 0 or pos in seen or row['split'] not in ('train', 'teacher_validation'):
            raise ValueError('Invalid pilot position or split')
        seen.add(pos)
        files = row['files']
        if (len(files) != 10 or sorted(f['index'] for f in files) != list(range(10))
                or len({f['path'] for f in files}) != 10):
            raise ValueError('Expected ten unique indexed candidates')
        for f in sorted(files, key=lambda x: x['index']):
            payload = payload_for(f['query'], f['document'], cfg)
            directory = out / 'teacher_calls' / f'{pos:04d}' / f"{f['index']:02d}"
            jobs.append((row, f, payload, directory))
    return jobs


def cached(directory, checksum, model):
    attempts = sorted(directory.glob('attempt_*.json'))
    if len(attempts) > MAX_RETRIES + 1:
        raise ValueError('Unexpected retry count in ' + str(directory))
    result, history = None, []
    for i, path in enumerate(attempts, start=1):
        a = read(path)
        history.append(a)
        if (a['attempt'] != i or a['payload_sha256'] != checksum or result is not None
                or a['status'] not in {'ok', 'fatal', 'retryable', 'started'}
                or (i < len(attempts) and a['status'] != 'retryable')):
            raise ValueError('Invalid teacher call history in ' + str(directory))
        if 'response' in a and digest(a['response']) != a['response_sha256']:
            raise ValueError('Teacher response digest changed: ' + str(path))
        if a['status'] == 'ok':
            result = validate(a['response'], model)
            if result != a['judgment']:
                raise ValueError('Cached teacher score changed: ' + str(path))
    return result, history


def collect(out, limit=None, client=None, sleep=time.sleep):
    out = Path(out)
    with exclusive(out):
        protocol = read(out / 'protocol.json')
        cfg = protocol.get('config', protocol)
        rows = read(out / 'data/teacher_inputs.json')
        cap, workers = cfg['max_api_attempts'], cfg['concurrency']
        if not (0 < cap <= 900 and 0 < workers <= 4) or (limit is not None and limit < 0):
            raise ValueError('Invalid teacher budget or concurrency')
        client = client or ConfiguredResponsesClient()
        verify_protocol(protocol, out, client.identity)
        lock = threading.Lock()
        stop = threading.Event()
        jobs = inventory(out, rows, cfg)
        unchanged(out / 'teacher_manifest.json', {
            'protocol_sha256': digest(protocol), 'inputs_sha256': digest(rows),
            'prompt': PROMPT, 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
            'provider': client.identity, 'max_retries_per_file': MAX_RETRIES,
            'maximum_api_attempts': cap, 'files': len(jobs)})
        pending, failures = [], []
        previous_count = scored_so_far = 0
        for job in jobs:
            row, f, payload, directory = job
            sha = digest(payload)
            if directory.exists():
                unchanged(directory / 'request.json', {'payload_sha256': sha, 'payload': payload})
            result, attempts = cached(directory, sha, cfg['teacher_model'])
            previous_count += len(attempts)
            if result is not None:
                scored_so_far += 1
            elif attempts and (attempts[-1]['status'] in ('fatal', 'started') or len(attempts) >= MAX_RETRIES + 1):
                state = attempts[-1]['status']
                failures.append({'position': row['position'], 'index': f['index'],
                    'last_status': 'interrupted_unknown_outcome_needs_operator_review' if state == 'started' else state})
                stop.set()
            else:
                pending.append((job, len(attempts)))
        new_count = 0
        room = min(cap - previous_count, limit if limit is not None else cap)

        def progress(stage):
            save(out / 'teacher_status.json', {'stage': stage, 'scored_files': scored_so_far,
                'total_files': len(jobs), 'attempts_reserved': previous_count + new_count,
                'max_api_attempts': cap, 'failures': failures, 'updated_at': now()})

        progress('collecting' if not stop.is_set() else 'blocked')

        def score(item):
            nonlocal new_count, scored_so_far
            (row, f, payload, directory), prior = item
            sha = digest(payload)
            for n in range(prior + 1, MAX_RETRIES + 2):
                with lock:
                    if stop.is_set() or new_count >= room:
                        return
                    unchanged(directory / 'request.json', {'payload_sha256': sha, 'payload': payload})
                    entry = {'attempt': n, 'started_at': now(), 'payload_sha256': sha, 'status': 'started'}
                    path = directory / f'attempt_{n:02d}.json'
                    if path.exists():
                        raise ValueError('Duplicate teacher attempt')
                    save(path, entry)  # Reserve persistently before any potentially billable request.
                    new_count += 1
                try:
                    response, transport = client.complete(payload, timeout=cfg['request_timeout_seconds'])
                    entry.update(response=response, response_sha256=digest(response), transport=transport)
                    if response.get('error') and not transport_retryable(None, response['error']):
                        raise TeacherIdentityError('Non-retryable provider response: ' + str(response['error']))
                    judgment = validate(response, cfg['teacher_model'])
                    entry.update(status='ok', judgment=judgment)
                except APITransportError as error:
                    entry.update(status='retryable' if transport_retryable(error.status, error) else 'fatal',
                                 http_status=error.status, error=str(error))
                except TeacherIdentityError as error:
                    entry.update(status='fatal', error=str(error))
                except (ValueError, TypeError, KeyError) as error:
                    entry.update(status='retryable', error=str(error))
                entry['finished_at'] = now()
                with lock:
                    save(path, entry)
                    if entry['status'] == 'ok':
                        scored_so_far += 1
                    if entry['status'] == 'fatal' or (entry['status'] != 'ok' and n == MAX_RETRIES + 1):
                        failures.append({'position': row['position'], 'index': f['index'], 'last_status': entry['status']})
                        stop.set()
                    if stop.is_set() or (entry['status'] == 'ok' and scored_so_far % 10 == 0):
                        progress('blocked' if stop.is_set() else 'collecting')
                if entry['status'] != 'retryable' or stop.is_set():
                    return
                sleep(min(2 ** n, 8))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(score, pending):
                pass
        records, by_pos, usage = [], {}, Counter()
        attempts_count = billed_responses = scored = 0
        for row, f, payload, directory in jobs:
            value, attempts = cached(directory, digest(payload), cfg['teacher_model'])
            attempts_count += len(attempts)
            for a in attempts:
                u = a.get('response', {}).get('usage')
                if isinstance(u, dict):
                    billed_responses += 1
                    usage.update({k: n for k, n in u.items() if type(n) is int})
                    for kind in ('input', 'output'):
                        details = u.get(kind + '_tokens_details') or {}
                        usage.update({kind + '_' + k: n for k, n in details.items() if type(n) is int})
            if value is not None:
                scored += 1
                by_pos.setdefault(row['position'], []).append({'index': f['index'], 'path': f['path'], **value,
                    'payload_sha256': digest(payload), 'response_sha256': attempts[-1]['response_sha256']})
        for row in rows:
            files = by_pos.get(row['position'], [])
            if len(files) == len(row['files']):
                records.append({k: row[k] for k in ('id', 'position', 'repository', 'split')} |
                               {'head': [f['path'] for f in files], 'scores': [f['score'] for f in files],
                                'files': files})
        summary = {'complete': scored == len(jobs), 'records': records, 'scored_files': scored, 'total_files': len(jobs),
                   'attempts': attempts_count, 'maximum_api_attempts': cap, 'usage': dict(usage),
                   'responses_with_reported_usage': billed_responses, 'failures': failures,
                   'budget_exhausted': scored != len(jobs) and attempts_count >= cap}
        save(out / 'teacher_results.json', summary)
        progress('complete' if summary['complete'] else 'blocked' if failures or summary['budget_exhausted'] else 'limited_run')
        return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit', type=int, help='Upper bound on new API attempts in this invocation (including retries)')
    args = parser.parse_args()
    result = collect(args.output.resolve(), args.limit)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    if result['failures'] or result['budget_exhausted'] or (args.limit is None and not result['complete']):
        raise SystemExit(1)
