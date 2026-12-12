"""Resume the frozen single-file pilot with provider-wide pacing after confirmed RPM rejection."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from collect_pointwise_teacher import (
    APITransportError, ConfiguredResponsesClient, DEFAULT_OUT, PROMPT, TeacherIdentityError, digest,
    exclusive, inventory, now, read, save, sha256_file, transport_retryable, unchanged, validate, verify_protocol)


POLICY = {'concurrency': 2, 'initial_interval_s': 6, 'cooldown_after_429_s': 65, 'max_interval_s': 15,
          'max_attempts_per_file_including_429': 8, 'max_non_429_attempts_per_file': 3}
TRANSIENT_HTTP = {408, 425, 500, 502, 503, 504}


def retry_kind(a):
    if a['status'] != 'retryable' or not transport_retryable(a.get('http_status'), a.get('error', '')):
        return None
    return 'rate' if a.get('http_status') == 429 else 'transient' if a.get('http_status') in TRANSIENT_HTTP else None


def cannot_retry(history):
    if not history or history[-1]['status'] == 'ok':
        return None
    if history[-1]['status'] == 'started':
        return 'interrupted_unknown_outcome_needs_operator_review'
    if not retry_kind(history[-1]):
        return 'nonretryable_or_unknown_failure'
    if len(history) >= POLICY['max_attempts_per_file_including_429']:
        return 'per_file_attempt_limit'
    if sum(retry_kind(a) != 'rate' for a in history) >= POLICY['max_non_429_attempts_per_file']:
        return 'non_429_attempt_limit'


def history_for(directory, payload, model):
    history = []
    expected = digest(payload)
    if directory.exists():
        if read(directory / 'request.json') != {'payload': payload, 'payload_sha256': expected}:
            raise ValueError('Historical teacher request changed: ' + str(directory))
    for i, p in enumerate(sorted(directory.glob('attempt_*.json')), 1):
        item = read(p)
        if (p.name != f'attempt_{i:02d}.json' or item['attempt'] != i or item['payload_sha256'] != expected
                or (history and (cannot_retry(history) or history[-1]['status'] == 'ok'))
                or item['status'] not in ('ok', 'fatal', 'started', 'retryable')):
            raise ValueError('Unexpected historical call sequence: ' + str(directory))
        if 'response' in item and digest(item['response']) != item['response_sha256']:
            raise ValueError('Response checksum mismatch: ' + str(p))
        if item['status'] == 'ok' and item['judgment'] != validate(item['response'], model):
            raise ValueError('Teacher judgment mismatch: ' + str(p))
        history.append(item)
    return history


def request(client, payload, cfg, entry):
    try:
        response, meta = client.complete(payload, timeout=cfg['request_timeout_seconds'])
        entry.update(response=response, transport=meta, response_sha256=digest(response))
        entry.update(judgment=validate(response, cfg['teacher_model']), status='ok')
    except APITransportError as e:
        status = e.status
        entry.update(error=str(e), http_status=status, status='retryable' if
            status in TRANSIENT_HTTP | {429} and transport_retryable(status, e) else 'fatal')
    except (TeacherIdentityError, ValueError, TypeError, KeyError) as e:
        entry.update(error=str(e), status='fatal')
    entry['finished_at'] = now()
    return entry


def summarize(rows, jobs, histories, failures, cap):
    files, usage = {}, Counter()
    attempts = responses = scored = 0
    for (row, f, payload, directory), history in zip(jobs, histories, strict=True):
        attempts += len(history)
        for item in history:
            u = item.get('response', {}).get('usage')
            if not isinstance(u, dict):
                continue
            responses += 1
            usage.update({k: n for k, n in u.items() if type(n) is int})
            for kind in ('input', 'output'):
                usage.update({kind + '_' + k: n for k, n in (u.get(kind + '_tokens_details') or {}).items()
                              if type(n) is int})
        if history and history[-1]['status'] == 'ok':
            a = history[-1]
            files.setdefault(row['position'], []).append({'index': f['index'], 'path': f['path'], **a['judgment'],
                'payload_sha256': a['payload_sha256'], 'response_sha256': a['response_sha256']})
            scored += 1
    records = []
    for row in rows:
        group = files.get(row['position'], [])
        if len(group) == len(row['files']):
            records.append({k: row[k] for k in ('id', 'position', 'repository', 'split')} |
                {'head': [f['path'] for f in group], 'scores': [f['score'] for f in group], 'files': group})
    return {'complete': scored == len(jobs), 'records': records, 'scored_files': scored, 'total_files': len(jobs),
            'attempts': attempts, 'maximum_api_attempts': cap, 'usage': dict(usage),
            'responses_with_reported_usage': responses, 'failures': failures,
            'budget_exhausted': scored != len(jobs) and attempts >= cap}


def resume(out, limit=None, client=None):
    out = Path(out)
    with exclusive(out):
        protocol = read(out / 'protocol.json')
        cfg = protocol['config']
        rows = read(out / 'data/teacher_inputs.json')
        client = client or ConfiguredResponsesClient()
        verify_protocol(protocol, out, client.identity)
        if limit is not None and limit < 0 or not 0 < cfg['max_api_attempts'] <= 900:
            raise ValueError('Invalid rate-limited pilot budget')
        jobs = inventory(out, rows, cfg)
        old = out / 'teacher_manifest.json'
        old_manifest = read(old)
        expected = {'protocol_sha256': digest(protocol), 'inputs_sha256': digest(rows), 'prompt': PROMPT,
                    'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(), 'provider': client.identity,
                    'max_retries_per_file': 2, 'maximum_api_attempts': cfg['max_api_attempts'], 'files': len(jobs)}
        if old_manifest != expected:
            raise ValueError('Frozen teacher manifest differs; cannot resume')
        histories = [history_for(directory, payload, cfg['teacher_model']) for _, _, payload, directory in jobs]
        counts_by_report = Counter(job[0]['position'] for job, h in zip(jobs, histories, strict=True)
                                   if h and h[-1]['status'] == 'ok')
        if not any(retry_kind(a) == 'rate' for h in histories for a in h):
            raise ValueError('This scheduling amendment requires an actual historical 429')
        known = {d.resolve() for _, _, _, d in jobs}
        if any(p.parent.resolve() not in known for p in (out / 'teacher_calls').rglob('attempt_*.json')):
            raise ValueError('Unknown teacher attempt outside pilot inventory')
        amend = out / 'teacher_scheduler_amendment.json'
        fixed = {'reason': 'Observed provider requests-per-minute 429s; only scheduling and retry policy change.',
            'original_manifest_sha256': sha256_file(old), 'protocol_sha256': sha256_file(out / 'protocol.json'),
            'previous_collector_sha256': sha256_file(Path(__file__).with_name('collect_pointwise_teacher.py')),
            'amended_scheduler_sha256': sha256_file(Path(__file__)), 'policy': POLICY,
            'max_api_attempts': cfg['max_api_attempts'], 'content_changes': False}
        initial_count = sum(len(h) for h in histories)
        if amend.exists():
            frozen = read(amend)
            if any(frozen.get(k) != v for k, v in fixed.items()):
                raise ValueError('Frozen scheduling amendment changed')
        else:
            save(amend, {**fixed, 'effective_at': now(), 'attempts_at_amendment': initial_count,
                         'completed_at_amendment': sum(bool(h and h[-1]['status'] == 'ok') for h in histories)})
        cap = cfg['max_api_attempts']
        bound = min(cap, initial_count + limit) if limit is not None else cap
        count = initial_count
        ok = sum(bool(h and h[-1]['status'] == 'ok') for h in histories)
        failures = []
        pending = deque()
        for j, h in enumerate(histories):
            reason = cannot_retry(h)
            if reason:
                failures.append({'position': jobs[j][0]['position'], 'index': jobs[j][1]['index'], 'last_status': reason})
            elif not h or h[-1]['status'] != 'ok':
                pending.append(j)
        pace_path = out / 'teacher_pacing_state.json'
        recent_rate = max((datetime.fromisoformat(a['finished_at']).timestamp() for h in histories for a in h
                           if retry_kind(a) == 'rate'), default=0)
        pace = read(pace_path) if pace_path.exists() else {'interval_seconds': POLICY['initial_interval_s'],
                                                          'next_start_unix': 0, 'cooldown_until_unix': 0}
        pace['cooldown_until_unix'] = max(pace['cooldown_until_unix'], recent_rate + POLICY['cooldown_after_429_s'])
        save(pace_path, pace)

        def status(stage):
            save(out / 'teacher_status.json', {'stage': stage, 'scheduler': 'rate_limited_resume',
                 'scored_files': ok, 'total_files': len(jobs), 'attempts_reserved': count,
                 'max_api_attempts': cap, 'failures': failures, 'updated_at': now(), **pace})

        status('collecting' if not failures else 'blocked')
        save(out / 'teacher_results.json', summarize(rows, jobs, histories, failures, cap))
        active = {}
        with ThreadPoolExecutor(max_workers=POLICY['concurrency']) as pool:
            while active or (pending and not failures and count < bound):
                ready = bool(pending and not failures and count < bound and len(active) < POLICY['concurrency'])
                delay = max(0., max(pace['next_start_unix'], pace['cooldown_until_unix']) - time.time())
                finished = set()
                if active:
                    finished = wait(active, timeout=delay if ready else None, return_when=FIRST_COMPLETED).done
                if finished:
                    for fut in finished:
                        j, path = active.pop(fut)
                        item = fut.result()
                        save(path, item)
                        histories[j][-1] = item
                        if item['status'] == 'ok':
                            ok += 1
                            pos = jobs[j][0]['position']
                            counts_by_report[pos] += 1
                            if ok % 10 == 0 or counts_by_report[pos] == 10:
                                save(out / 'teacher_results.json', summarize(rows, jobs, histories, failures, cap))
                        else:
                            reason = cannot_retry(histories[j])
                            if retry_kind(item) == 'rate':
                                pace['interval_seconds'] = min(POLICY['max_interval_s'], 2 * pace['interval_seconds'])
                                pace['cooldown_until_unix'] = time.time() + POLICY['cooldown_after_429_s']
                                save(pace_path, pace)
                            if reason:
                                failures.append({'position': jobs[j][0]['position'], 'index': jobs[j][1]['index'],
                                                 'last_status': reason})
                            else:
                                pending.appendleft(j)
                        if item['status'] != 'ok' or ok % 10 == 0:
                            status('blocked' if failures else 'collecting')
                    continue
                if not ready:
                    continue
                if delay:
                    if not active:
                        time.sleep(delay)
                    continue
                j = pending.popleft()
                _, _, payload, directory = jobs[j]
                checksum = digest(payload)
                unchanged(directory / 'request.json', {'payload_sha256': checksum, 'payload': payload})
                n = len(histories[j]) + 1
                path = directory / f'attempt_{n:02d}.json'
                if path.exists():
                    raise ValueError('Attempt already exists')
                entry = {'attempt': n, 'started_at': now(), 'payload_sha256': checksum, 'status': 'started'}
                save(path, entry)
                histories[j].append(entry)
                count += 1
                pace['next_start_unix'] = time.time() + pace['interval_seconds']
                save(pace_path, pace)
                active[pool.submit(request, client, payload, cfg, entry.copy())] = j, path
                if count % 10 == 0:
                    status('collecting')
        result = summarize(rows, jobs, histories, failures, cap)
        save(out / 'teacher_results.json', result)
        status('complete' if result['complete'] else 'blocked' if failures or result['budget_exhausted'] else 'limited_run')
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    result = resume(args.output.resolve(), args.limit)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    if result['failures'] or result['budget_exhausted'] or (args.limit is None and not result['complete']):
        raise SystemExit(1)
