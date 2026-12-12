"""Resumable SWE2294 orchestration around the frozen LocAgent smoke adapter.

The original prompts, tools, parser and sampling are unchanged. Completed
responses are replayed after interruption; infrastructure faults never become
benchmark zeroes. Gold is opened only by the parent after all cases finish.
"""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

from . import locagent as core
from .locagent_prefetch import MAX_WORKERS, OrderedPrefetch
from .snapshot import sha256_file

SELECTION_SHA256 = '59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539'
EXPECTED_COUNT = 2294
MODEL_FAILURE_PREFIXES = (
    'Context overflow:',
    'Generation exhausted its output budget or was truncated',
    'Expected nonempty author Qwen text tool-call protocol',
    'Hard interaction limit reached without finish',
)
IMPLEMENTATIONS = (
    'src/bug_localization/locagent.py', 'src/bug_localization/locagent_full.py',
    'src/bug_localization/snapshot.py', 'scripts/retrieval/run_locagent_full.py',
    'scripts/experiments/control_locagent_full_swe.py',
    'scripts/analysis/audit_locagent.py', 'scripts/analysis/audit_locagent_full.py',
    'scripts/datasets/prepare_locagent_full_swe.py', 'src/bug_localization/locagent_prefetch.py',
)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8', errors='backslashreplace')
    return hashlib.sha256(encoded).hexdigest()


def write_json(path, value):
    """Escaping JSON preserves lone surrogate values without breaking UTF-8 IO."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def is_model_failure(error):
    return isinstance(error, ValueError) and str(error).startswith(MODEL_FAILURE_PREFIXES)


class InfrastructureError(RuntimeError):
    pass


def stable_model_identity(manifest):
    keys = ('source_repository', 'source_revision', 'source_files_sha256', 'gguf_sha256',
            'server_sha256', 'model_alias', 'quantization', 'context', 'slots',
            'cuda_visible_devices', 'gpu_layers_requested', 'model_layers', 'gpu_only',
            'flash_attention', 'kv_cache', 'no_context_shift', 'command')
    return {key: manifest[key] for key in keys}


def protocol_config(config):
    # A restart gets a fresh server manifest, with identical verified parameters.
    return {key: value for key, value in config.items() if key != 'server_manifest'}


def expected_payload(model, messages, tools, seed):
    from util.runtime.fn_call_converter import convert_fncall_messages_to_non_fncall_messages, STOP_WORDS
    return {'model': model.alias,
            'messages': convert_fncall_messages_to_non_fncall_messages(messages, tools, add_in_context_learning_example=False),
            'temperature': model.config['temperature'], 'top_p': 0.8, 'top_k': 0, 'min_p': 0,
            'repeat_penalty': 1.05, 'repeat_last_n': model.config['max_context_tokens'],
            'seed': seed, 'stop': STOP_WORDS, 'max_tokens': model.config['max_new_tokens'],
            'stream': False, 'cache_prompt': True}


class ReplayModel:
    """Replay completed API responses, retaining the exact original artifacts."""
    def __init__(self, model, previous=None):
        self.model = model
        self.previous = Path(previous) if previous is not None else None
        self.infrastructure_error = None

    def _validate_response(self, record):
        response = record['server_response']
        if record['response_sha256'] != digest(response):
            raise InfrastructureError('Cached raw response checksum differs')
        if response.get('model') != self.model.alias:
            raise InfrastructureError('Response model identity differs from pinned local service')
        if len(response.get('choices', [])) != 1:
            raise InfrastructureError('Expected exactly one model completion')
        return response

    def complete(self, messages, tools, path, seed):
        path = Path(path)
        payload = expected_payload(self.model, messages, tools, seed)
        previous = self.previous / path.name if self.previous is not None else None
        try:
            if previous is not None and previous.exists():
                saved = read(previous)
                if (saved.get('payload') != payload or saved.get('request_sha256') != digest(payload)):
                    raise InfrastructureError('Resume request identity differs; refusing to resample')
                if saved.get('status') == 'ok':
                    response = self._validate_response(saved)
                    if (response['choices'][0]['finish_reason'] != 'stop' or response.get('truncated')
                            or not response['choices'][0]['message'].get('content')):
                        raise InfrastructureError('Successful cached response is not a complete generation')
                    write_json(path, {**saved, 'replayed_from': str(previous)})
                    return response
                if saved.get('status') == 'failed' and saved.get('failure_kind') == 'model':
                    if 'server_response' in saved:
                        self._validate_response(saved)
                    write_json(path, {**saved, 'replayed_from': str(previous)})
                    raise ValueError(saved['error'])
                # Interrupted transport/API attempts remain in the old attempt.
                # Only requests without a committed model response are resubmitted.
                if 'server_response' in saved:
                    raise InfrastructureError('Unclassified completed response cannot be resampled')
                if not (saved.get('status') == 'running' or
                        (saved.get('status') == 'failed' and saved.get('failure_kind') == 'infrastructure')):
                    raise InfrastructureError('Unclassified cached request cannot be resampled')
            response = self.model.complete(messages, tools, path, seed)
            saved = read(path)
            self._validate_response(saved)
            return response
        except Exception as error:
            failure_kind = 'model' if is_model_failure(error) else 'infrastructure'
            if path.exists():
                saved = read(path)
                saved['failure_kind'] = failure_kind
                if failure_kind == 'infrastructure':
                    saved.update(status='failed', error_type=type(error).__name__, error=str(error))
                write_json(path, saved)
            if failure_kind == 'infrastructure':
                self.infrastructure_error = f'{type(error).__name__}: {error}'
            raise


def verify_terminal(folder, terminal, record, identity_sha256):
    expected = {key: record[key] for key in ('instance_id', 'base_commit', 'dataset_row_index')}
    if (any(terminal.get(k) != v for k, v in expected.items())
            or terminal.get('identity_sha256') != identity_sha256
            or terminal.get('status') not in ('ok', 'failed')):
        raise InfrastructureError('Completed case identity differs')
    if (sha256_file(folder / 'prediction.json') != terminal['prediction_sha256']
            or sha256_file(folder / 'audit.json') != terminal['audit_sha256']):
        raise InfrastructureError('Completed case artifact checksum differs')
    audited = read(folder / 'audit.json')
    if audited['status'] != 'passed':
        raise InfrastructureError('Completed case independent audit did not pass')
    run = folder.parent.parent
    artifacts = audited['artifacts_sha256']
    if not artifacts:
        raise InfrastructureError('Completed case has no artifact inventory')
    for relative, expected_hash in artifacts.items():
        path = run / relative
        if not path.resolve().is_relative_to(run.resolve()) or sha256_file(path) != expected_hash:
            raise InfrastructureError('Completed case evidence changed: ' + relative)
    prediction = read(folder / 'prediction.json')
    if prediction['status'] != terminal['status']:
        raise InfrastructureError('Completed case status differs from prediction')
    return prediction


def checkpoint(output, records, predictions, identity_sha256, active=None, stopped_error=None):
    selected, attempted = len(records), len(predictions)
    pending = selected - attempted
    failures = sum(p['status'] == 'failed' for p in predictions)
    status = ('stopped' if stopped_error else 'running') if pending else ('completed_with_failures' if failures else 'completed')
    summary = {'status': status, 'is_final': pending == 0, 'identity_sha256': identity_sha256,
               'selected_samples': selected, 'attempted_samples': attempted,
               'successful_samples': attempted - failures, 'failed_samples': failures,
               'pending_samples': pending, 'requested_trajectories': selected * 2,
               'successful_trajectories': sum(p['successful_trajectories'] for p in predictions),
               'valid_trajectories': sum(p['valid_trajectories'] for p in predictions),
               **{key: sum(p[key] for p in predictions) for key in ('tool_calls', 'tool_errors', 'parse_errors')},
               'metrics': None, 'updated_at': now(), 'active': active,
               'scope': 'Frozen local SWE2294, one seed, two independent trajectories per report',
               'failure_policy': 'Both trajectories required; model failures zero; infrastructure stops with pending cases'}
    if stopped_error:
        summary['infrastructure_error'] = stopped_error
    write_json(output / 'summary.json', summary)
    write_json(output / 'progress.json', {key: summary[key] for key in
               ('status', 'selected_samples', 'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples', 'active', 'updated_at')})
    temporary = output / 'predictions.jsonl.tmp'
    with temporary.open('w') as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=True) + '\n')
    temporary.replace(output / 'predictions.jsonl')
    return summary


def case_worker(project, output, record, config, model, wait_for_inference=None):
    """Fresh fork releases all repository graphs and retrieval buffers on exit."""
    folder = output / 'cases' / record['instance_id']
    folder.mkdir(parents=True, exist_ok=True)
    core.write_json, core.digest = write_json, digest
    try:
        write_json(folder / 'phase.json', {'phase': 'indexing', 'updated_at': now()})
        with (folder / 'index.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
            operations, proof = core.prepare_issue(record, output)
        write_json(folder / 'source_graph.json', proof)
        if wait_for_inference is not None:
            ready = {'phase': 'waiting_for_inference', 'worker_pid': os.getpid(),
                     'ready_monotonic': time.monotonic(), 'updated_at': now()}
            write_json(folder / 'prefetch.json', ready)
            write_json(folder / 'phase.json', ready)
            wait_for_inference()
        samples = []
        for sample in range(config['num_samples']):
            canonical = folder / f'sample_{sample:02d}'
            if canonical.exists():
                result = read(canonical / 'trajectory.json')
                if result['status'] not in ('ok', 'failed'):
                    raise InfrastructureError('Existing terminal trajectory is unfinished')
                samples.append(result)
                continue
            attempts = folder / 'attempts' / f'sample_{sample:02d}'
            attempts.mkdir(parents=True, exist_ok=True)
            previous_attempts = sorted(attempts.glob('attempt_*'))
            previous = previous_attempts[-1] if previous_attempts else None
            attempt = attempts / f'attempt_{len(previous_attempts):04d}'
            replay = ReplayModel(model, previous)
            write_json(folder / 'phase.json', {'phase': 'localizing', 'sample': sample, 'attempt': str(attempt), 'updated_at': now()})
            result = core.trajectory(record, operations, replay, config, attempt, sample)
            if replay.infrastructure_error:
                raise InfrastructureError(replay.infrastructure_error)
            if result['status'] == 'failed' and not str(result.get('error', '')).startswith(MODEL_FAILURE_PREFIXES):
                raise InfrastructureError('Unclassified trajectory failure: ' + str(result.get('error')))
            attempt.rename(canonical)
            samples.append(result)
        from util.process_output import get_loc_results_from_raw_outputs, merge_sample_locations
        outputs = [s['final_output'] for s in samples if s['status'] == 'ok' and s['final_output'].strip()]
        files, modules, entities, valid = [], [], [], 0
        if outputs:
            parsed = get_loc_results_from_raw_outputs(record['instance_id'], outputs)
            valid = sum(bool(p) for p in parsed[0])
            files, modules, entities = merge_sample_locations(*parsed, ranking_method='mrr')
        prediction = {'instance_id': record['instance_id'], 'base_commit': record['base_commit'],
                      'status': 'ok' if valid == config['num_samples'] else 'failed',
                      'ranked_files': files, 'ranked_modules': modules, 'ranked_entities': entities,
                      'successful_trajectories': len(outputs), 'valid_trajectories': valid,
                      'tool_calls': sum(len(s['tool_calls']) for s in samples),
                      'tool_errors': sum(t['status'] != 'ok' for s in samples for t in s['tool_calls']),
                      'parse_errors': sum(len(s.get('parse_errors', [])) for s in samples)}
        write_json(folder / 'prediction.json', prediction)
        write_json(folder / 'phase.json', {'phase': 'awaiting_independent_audit', 'updated_at': now()})
    except BaseException as error:
        write_json(folder / 'worker_error.json', {'error_type': type(error).__name__, 'error': str(error),
                   'traceback': traceback.format_exc(), 'updated_at': now()})
        raise


def validate_data(project, config):
    records_path = project / config['records']
    data = read(project / config['data_manifest'])
    records = core.read_jsonl(records_path)
    core.validate_inputs(records)
    if len(records) != EXPECTED_COUNT or config['max_samples'] != EXPECTED_COUNT:
        raise ValueError('LocAgent full requires all 2294 frozen reports')
    if (data['records_sha256'] != sha256_file(records_path)
            or data['gold_sha256'] != sha256_file(project / config['gold'])
            or data['selection_sha256'] != SELECTION_SHA256):
        raise ValueError('Full data preparation identity differs')
    for source in data['raw_source_files']:
        if sha256_file(Path(source['path'])) != source['sha256']:
            raise ValueError('Frozen source dataset file changed')
    selection = read(project / config['selection_manifest'])
    if (selection['selection_sha256'] != SELECTION_SHA256
            or sha256_file(project / config['selection_manifest']) != data['selection_manifest_sha256']):
        raise ValueError('Frozen full2294 selection changed')
    if [r['instance_id'] for r in records] != data['instance_ids']:
        raise ValueError('Prepared inference identities differ')
    return records, data


def make_identity(project, config, model, data):
    return {'config': protocol_config(config), 'author_commit': core.AUTHOR_COMMIT,
            'model': stable_model_identity(model.manifest), 'records_sha256': data['records_sha256'],
            'data_manifest_sha256': sha256_file(project / config['data_manifest']),
            'implementation_sha256': {name: sha256_file(project / name) for name in IMPLEMENTATIONS},
            'dependencies': {name: version(name) for name in (
                'numpy', 'scipy', 'networkx', 'libcst', 'tree-sitter', 'litellm',
                'llama-index-core', 'llama-index-retrievers-bm25', 'bm25s', 'tokenizers', 'pydantic', 'openai')},
            'python_version': sys.version, 'pythonhashseed': os.environ.get('PYTHONHASHSEED')}


def validate_existing_identity(previous, identity):
    if previous.get('identity_sha256') != digest(previous.get('identity')) or previous['identity'] != identity:
        raise InfrastructureError('Frozen run/model/data/implementation differs; use a new experiment')


def inference_queue_seconds(folder, worker_pid, submitted, released):
    path = folder / 'prefetch.json'
    if path.exists():
        ready = read(path)
        if ready['worker_pid'] == worker_pid and submitted <= ready['ready_monotonic'] < released:
            return released - ready['ready_monotonic']
    return 0.0


def run(project, config, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if (config['num_samples'], config['max_steps'], config['max_context_tokens'], config['max_new_tokens'],
            config['temperature'], config['seed']) != (2, 20, 32768, 2048, 1.0, 42):
        raise ValueError('Frozen full protocol differs from the validated 7B smoke settings')
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('Set PYTHONHASHSEED=0 before starting Python for deterministic replay')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    core.write_json, core.digest = write_json, digest
    predictions, records, identity_hash = [], [], None
    prefetch_limit = int(os.environ.get('LOCAGENT_PREFETCH_WORKERS', MAX_WORKERS))

    def worker(record, wait_for_inference):
        folder = output / 'cases' / record['instance_id']
        with (folder / 'worker.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
            case_worker(project, output, record, config, model, wait_for_inference)

    pool = OrderedPrefetch(prefetch_limit, worker)
    def stop_signal(signum, frame):
        raise InterruptedError('LocAgent runner received stop signal; preserve pending case')
    previous_handler = signal.signal(signal.SIGTERM, stop_signal)
    try:
        records, data = validate_data(project, config)
        upstream = core.prepare_upstream(project, config, output)
        model = core.LocalModel(project, config)
        gpu = read((project / config['server_manifest']).parent / 'gpu_verification.json')
        if (not model.manifest['gpu_only'] or gpu['status'] != 'verified'
                or gpu['offloaded_layers'] != gpu['total_layers'] or gpu['total_layers'] != 29
                or not 1 <= gpu['graph_splits'] <= 2):
            raise ValueError('Full LocAgent requires verified all-layer GPU inference')
        identity = make_identity(project, config, model, data)
        identity_hash = digest(identity)
        manifest_path = output / 'manifest.json'
        manifest = {'config': config, 'config_sha256': digest(config), 'author_commit': core.AUTHOR_COMMIT,
                    'upstream': str(upstream), 'model': model.identity,
                    'records_sha256': data['records_sha256'], 'data_manifest_sha256': identity['data_manifest_sha256'],
                    'adapter_sha256': sha256_file(project / 'src/bug_localization/locagent.py'),
                    'prediction_inputs': sorted(core.INPUT_FIELDS), 'identity': identity,
                    'implementation_sha256': identity['implementation_sha256'], 'identity_sha256': identity_hash,
                    'selection_sha256': SELECTION_SHA256, 'created_at': now()}
        if manifest_path.exists():
            validate_existing_identity(read(manifest_path), identity)
        else:
            write_json(manifest_path, manifest)
        write_json(output / 'sessions' / (str(time.time_ns()) + '.json'),
                   {'pid': os.getpid(), 'started_at': now(), 'server': model.identity,
                    'config': config, 'identity_sha256': identity_hash, 'prefetch_workers': prefetch_limit})
        sys.path.insert(0, str(project / 'scripts/analysis'))
        import audit_locagent_full as independent
        protocol = independent.author_protocol(upstream)
        source_manifests = {item['instance_id']: item for item in data['samples']}
        submitted = {}

        def pending_jobs():
            for position, record in enumerate(records, 1):
                folder = output / 'cases' / record['instance_id']
                if (folder / 'terminal.json').exists():
                    continue
                if shutil.disk_usage(output).free < config['min_free_disk_bytes']:
                    raise InfrastructureError('Insufficient free disk for new case; pending cases preserved')
                source = source_manifests[record['instance_id']]
                if sha256_file(Path(source['source_snapshot_manifest_path'])) != source['source_snapshot_manifest_sha256']:
                    raise InfrastructureError('Frozen pre-fix snapshot manifest changed')
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / 'input.json', record)
                submitted[position] = time.monotonic(), now()
                yield position, (record,)

        jobs = pending_jobs()
        for position, record in enumerate(records, 1):
            folder = output / 'cases' / record['instance_id']
            terminal_path = folder / 'terminal.json'
            if terminal_path.exists():
                terminal = read(terminal_path)
                if terminal['position'] != position:
                    raise InfrastructureError('Resume case position differs')
                predictions.append(verify_terminal(folder, terminal, record, identity_hash))
                continue
            pool.fill(jobs)
            # Verify the dedicated service immediately before releasing this case's gate.
            props = core.request_json(model.endpoint, '/props', timeout=10)
            if Path(props['model_path']).resolve() != Path(model.manifest['gguf_path']).resolve():
                raise InfrastructureError('Local model service changed while running')
            started, started_at = submitted.pop(position)
            released = time.monotonic()
            pid = pool.start_head(position)
            active = {'position': position, 'instance_id': record['instance_id'], 'started_at': started_at,
                      'head_started_at': now(), 'worker_pid': pid, 'workers_in_window': len(pool),
                      'prefetch_limit': prefetch_limit}
            checkpoint(output, records, predictions, identity_hash, active)
            print(f'[{position}/{len(records)}] LocAgent {record["instance_id"]}', flush=True)
            while True:
                exitcode = pool.wait_head(timeout=20)
                queued = inference_queue_seconds(folder, pid, started, released)
                elapsed = time.monotonic() - started - queued
                if elapsed > config['case_timeout_seconds']:
                    raise InfrastructureError('Case exceeded time budget; no terminal prediction committed')
                if exitcode is not None:
                    break
                active.update(elapsed_seconds=elapsed, inference_queue_seconds=queued)
                if (folder / 'phase.json').exists():
                    active['phase'] = read(folder / 'phase.json')
                checkpoint(output, records, predictions, identity_hash, active)
            if exitcode != 0:
                detail = read(folder / 'worker_error.json') if (folder / 'worker_error.json').exists() else {}
                raise InfrastructureError(f'Worker exit {exitcode}: {detail.get("error", "see worker.log")}')
            active['phase'] = {'phase': 'independent_audit'}
            checkpoint(output, records, predictions, identity_hash, active)
            prediction = read(folder / 'prediction.json')
            audited = independent.audit_case(output, record, prediction, config, model.alias, protocol=protocol)
            if audited['status'] != 'passed':
                raise InfrastructureError('Independent case audit failed: ' + str(audited.get('errors')))
            write_json(folder / 'audit.json', audited)
            terminal = {key: record[key] for key in ('instance_id', 'base_commit', 'dataset_row_index')}
            terminal.update(position=position, status=prediction['status'], identity_sha256=identity_hash,
                            prediction_sha256=sha256_file(folder / 'prediction.json'),
                            audit_sha256=sha256_file(folder / 'audit.json'),
                            elapsed_seconds=time.monotonic() - started - queued,
                            inference_queue_seconds=queued, completed_at=now())
            write_json(terminal_path, terminal)
            predictions.append(prediction)
            summary = checkpoint(output, records, predictions, identity_hash)
            print(json.dumps({'position': position, 'status': prediction['status'],
                              'successful': summary['successful_samples'], 'failed': summary['failed_samples'],
                              'pending': summary['pending_samples']}), flush=True)
        # No child remains when evaluation labels enter the parent process.
        scores = core.evaluate(predictions, core.read_jsonl(project / config['gold']))
        write_json(output / 'evaluation.json', scores)
        summary = checkpoint(output, records, predictions, identity_hash)
        summary.update(metrics=scores['metrics'], denominator=len(records), metric_note=scores['metric_note'])
        write_json(output / 'summary.json', summary)
        return summary
    except BaseException as error:
        pool.stop_all()
        write_json(output / 'infrastructure_error.json', {'error_type': type(error).__name__, 'error': str(error),
                   'traceback': traceback.format_exc(), 'updated_at': now()})
        if records and identity_hash is not None:
            checkpoint(output, records, predictions, identity_hash, stopped_error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        lock.close()
