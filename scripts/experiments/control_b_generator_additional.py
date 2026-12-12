"""Schedule the additional local B generators with unchanged scientific backends."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/b_generator_swap_additional_20261205.json'
EXTENSION = ROOT / 'configs/experiments/b_generator_swap_additional_distilled_20261205.json'
GENERATOR = 'scripts/experiments/run_b_generator_additional_generate.py'
DOWNSTREAM = 'scripts/experiments/run_b_generator_additional_downstream.py'
EVALUATOR = 'scripts/analysis/evaluate_b_generator_additional.py'
HELPERS = ROOT / 'scripts/experiments/pipeline_b_generator_downstream.py'
_spec = importlib.util.spec_from_file_location('additional_scheduler_process_helpers', HELPERS)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
process_info, same_process, checked_signal = _helpers.process_info, _helpers.same_process, _helpers.checked_signal


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError('Frozen additional execution protocol changed: ' + str(path))
    save(path, value)


def free_memory():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in (line.split(',') for line in raw.splitlines())}


def child_pids(pid):
    try:
        return [int(v) for v in (Path('/proc') / str(pid) / 'task' / str(pid) / 'children').read_text().split()]
    except FileNotFoundError:
        return []


class SchedulerGuard:
    """Pause scheduler PIDs only; pre-existing stopped processes remain untouched."""
    def __init__(self, old_root, identity_path):
        self.old_root, self.identity_path = old_root, identity_path
        self.identities = read(identity_path) if identity_path.exists() else {}
        self.paused = {}

    def discover(self):
        result = []
        pipeline_path = self.old_root / 'full/pipeline_status.json'
        pipeline = read(pipeline_path) if pipeline_path.exists() else {}
        for role, path, script in (
            ('pipeline', pipeline_path, 'pipeline_b_generator_downstream.py'),
            ('controller', self.old_root / 'full/status.json', 'control_b_generator_swap.py')):
            if not path.exists():
                continue
            saved = read(path)
            pid = saved.get('pid')
            if type(pid) is not int:
                raise ValueError('Missing original scheduler PID: ' + role)
            current = process_info(pid)
            if current is None or current['state'] in ('Z', 'X'):
                continue
            if not any(Path(word).name == script for word in current['cmdline'].split()):
                raise RuntimeError('Refuse unknown scheduler command: ' + str(pid))
            known = self.identities.get(role)
            if known is not None and (known['pid'], known['starttime']) != (pid, current['starttime']):
                raise RuntimeError('Original scheduler PID/starttime changed: ' + role)
            declared = pipeline.get('controller') if role == 'controller' else None
            if declared and (declared['pid'], declared['starttime']) != (pid, current['starttime']):
                raise RuntimeError('Controller differs from the original pipeline identity')
            self.identities[role] = {k: current[k] for k in ('pid', 'starttime', 'cmdline')}
            result.append((role, current))
        save(self.identity_path, self.identities)
        return result

    def acquire(self):
        # Stop the sidecar before its controller: it may otherwise resume that controller during handoff.
        for role, identity in self.discover():
            current = same_process(identity)
            if current is None or current['state'] in ('Z', 'X'):
                continue
            if role in self.paused:
                if current['state'] not in ('T', 't'):
                    raise RuntimeError('Owned scheduler was externally resumed: ' + role)
                continue
            if current['state'] in ('T', 't'):
                continue
            self.paused[role] = identity
            checked_signal(identity, signal.SIGSTOP)
            deadline = time.monotonic() + 5
            while True:
                current = same_process(identity)
                if current is None or current['state'] in ('Z', 'X', 'T', 't'):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('Original scheduler did not pause: ' + role)
                time.sleep(.05)
        # The first snapshot may precede an already-finishing sidecar's final SIGCONT.
        for role, identity in self.discover():
            current = same_process(identity)
            if current and current['state'] not in ('Z', 'X', 'T', 't'):
                self.paused[role] = identity
                checked_signal(identity, signal.SIGSTOP)
                deadline = time.monotonic() + 5
                while same_process(identity) and same_process(identity)['state'] not in ('Z', 'X', 'T', 't'):
                    if time.monotonic() > deadline:
                        raise RuntimeError('Original scheduler did not pause after handoff: ' + role)
                    time.sleep(.05)

    def release(self):
        errors = []
        for role, identity in reversed(list(self.paused.items())):
            try:
                current = same_process(identity)
                if current and current['state'] not in ('Z', 'X'):
                    checked_signal(identity, signal.SIGCONT)
                del self.paused[role]
            except BaseException as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError('Failed to restore original scheduler: ' + '; '.join(errors))

    def active_worker_blockers(self):
        """Catch workers spawned before SIGSTOP, including those not in status yet."""
        schedulers = self.discover()
        scheduler_pids = {identity['pid'] for _, identity in schedulers}
        blockers = []
        for _, parent in schedulers:
            for pid in child_pids(parent['pid']):
                child = process_info(pid)
                if child is None or child['state'] in ('Z', 'X') or pid in scheduler_pids:
                    continue
                words = child['cmdline'].split()
                script_names = {Path(word).name for word in words}
                if any(name.startswith('evaluate_b_generator_') and name.endswith('.py') for name in script_names):
                    continue  # These frozen evaluators perform CPU audits only.
                if 'run_b_generator_retrieval.py' in script_names and '--stage' in words and '--model' in words:
                    stage, arm = words[words.index('--stage') + 1], words[words.index('--model') + 1]
                    if stage == 'retrieve':
                        logs = [self.old_root / 'full' / f'{prefix}{arm}.log'
                                for prefix in ('pipeline_retrieval_', 'retrieval_')]
                        if any(path.exists() and b'Encoded 1/1 new texts' in path.read_bytes() for path in logs):
                            continue  # Existing small encoder is already reflected in free memory.
                blockers.append({'pid': pid, 'cmdline': child['cmdline']})
        return blockers


def scientific_hashes(config_path, cfg, extension):
    root, old_root = ROOT / cfg['output'], ROOT / cfg['reference_root']
    previous = read(old_root / 'full/protocol.json')['files_sha256']
    for path, checksum in previous.items():
        if sha(path) != checksum:
            raise ValueError('Original frozen file changed: ' + path)
    files = set(map(Path, previous))
    files.update([Path(__file__), HELPERS, config_path, EXTENSION, ROOT / GENERATOR, ROOT / DOWNSTREAM,
        ROOT / EVALUATOR, ROOT / 'src/bug_localization/b_generator_additional.py',
        ROOT / 'scripts/experiments/prepare_b_generator_additional.py', root / 'selection.json',
        root / 'smoke_selection.json', root / 'primary_protocol.json', root / 'experiment_plan.json',
        old_root / 'full/protocol.json', ROOT / cfg['download_source_manifest']])
    runtime = ROOT / cfg['isolated_accelerate']
    files.update(p for p in runtime.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    return {str(p): sha(p) for p in sorted(files)}


def check_hashes(hashes):
    for path, checksum in hashes.items():
        if sha(path) != checksum:
            raise ValueError('Frozen scientific file changed: ' + path)


def complete(value, positions, generation=False):
    names = ('processed', 'successful', 'failed', 'pending') if generation else ('attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')
    attempted, success, failed, pending = names
    return (value.get('status') == 'completed' and value.get('selected_samples') == len(positions)
        and value.get('requested_positions', value.get('positions')) == positions
        and value.get(attempted) == len(positions) and value.get(pending) == 0
        and value.get(success, -1) + value.get(failed, -1) == len(positions))


def download_ready(root):
    status_path = root / 'downloads/qwen25_7b_status.json'
    verification_path = root / 'downloads/qwen25_7b_verification.json'
    if not status_path.exists():
        return False
    status = read(status_path)
    if status.get('status') in ('failed', 'stopped', 'error'):
        raise RuntimeError('Qwen download stopped: ' + json.dumps(status))
    if status.get('status') != 'completed' or not verification_path.exists():
        return False
    verification = read(verification_path)
    if verification.get('status') != 'passed':
        raise ValueError('Completed Qwen download lacks passed verification')
    return True


def smoke_gate(root, hashes, arms, seeds):
    value = read(root / 'smoke/status.json')
    if value.get('status') != 'completed' or value.get('files_sha256') != hashes:
        raise ValueError('Completed smoke with identical scientific files is required')
    for arm in arms:
        for seed in seeds:
            result = value['validated_arms'][arm][str(seed)]
            if result['attempted_samples'] != 3 or result['pending_samples'] != 0 or result['successful_samples'] < 1:
                raise ValueError('Each model/seed needs all three smoke attempts and at least one success')


def stop_worker(worker):
    process = worker['process']
    if process.poll() is None:
        identity = worker['identity']
        try:
            checked_signal(identity, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                checked_signal(identity, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
    worker['handle'].close()


def summary_path(root, arm, stage):
    if stage == 'generation':
        return root / arm / 'generation_status.json'
    if stage == 'retrieve':
        return root / arm / 'retrieval/summary.json'
    return root / arm / 'distilled' / stage / 'summary.json'


def evaluation_complete(root, phase, positions, cfg, extension):
    suffix = '_smoke' if phase == 'smoke' else ''
    expected_final = phase == 'full'
    selection_sha = read(root / 'selection.json')['selection_sha256']
    reports = {}
    for label in ('additional', 'retrieval', 'distilled'):
        path = root / ('evaluation_' + label + suffix) / 'comparison.json'
        value = read(path)
        if (value.get('status') != 'completed' or value.get('is_final') != expected_final
                or value.get('selected_samples') != len(positions) or value.get('selection_sha256') != selection_sha
                or value.get('primary_partition') != 'test1294'):
            raise ValueError('Incomplete/mismatched final evaluation: ' + label)
        if label == 'additional' and (set(value['arms']) != set(cfg['arms']) or value['seeds'] != extension['seeds'] or set(value['reports']) != {'retrieval', 'distilled'}):
            raise ValueError('Additional comparison scope changed')
        if label == 'distilled' and (value['seeds'] != extension['seeds'] or value['bundle_manifest_sha256'] != extension['manifest_sha256'] or value['primary_variant'] != 'full_distilled'):
            raise ValueError('Frozen distilled comparison identity changed')
        if label == 'retrieval' and value['stages'] != ['B', 'AB']:
            raise ValueError('Retrieval comparison stages changed')
        reports[label] = {'path': str(path), 'sha256': sha(path)}
    return reports


def run_phase(phase, config_path, cfg, extension, hashes, guard, poll_seconds):
    root = ROOT / cfg['output']
    folder = root / phase
    folder.mkdir(parents=True, exist_ok=True)
    positions = read(root / 'smoke_selection.json')['positions'] if phase == 'smoke' else list(range(1, 2295))
    if phase == 'smoke' and positions != [1, 1163, 1374]:
        raise ValueError('Smoke selection changed')
    if phase == 'full':
        smoke_gate(root, hashes, cfg['arms'], extension['seeds'])
    freeze(folder / 'protocol.json', {'phase': phase, 'positions': positions, 'files_sha256': hashes,
        'scheduling': 'Independent arm generation/retrieval/paired-seed pipeline; Gemma generation first with both GPUs; original scheduler guard around heavy jobs'})
    state = {'status': 'starting', 'phase': phase, 'pid': os.getpid(), 'started_at': now(),
             'files_sha256': hashes, 'expected_per_arm': len(positions), 'arms': {arm: {} for arm in cfg['arms']}}
    workers = {}
    stages = ['generation', 'retrieve'] + [f'seed{seed}' for seed in extension['seeds']]
    next_stage = {arm: 0 for arm in cfg['arms']}
    subset = ['--positions', ','.join(map(str, positions))] if phase == 'smoke' else []
    def publish():
        state['updated_at'] = now()
        state['paused_original_schedulers'] = guard.paused
        save(folder / 'status.json', state)
        save(root / 'queue_status.json', {'status': state['status'], 'phase': phase, 'pid': os.getpid(),
             'updated_at': now(), 'arms': state['arms'], 'paused_original_schedulers': guard.paused})
    def start(key, stage, argv, devices, heavy=False):
        path = folder / f'{stage}_{key}.log'
        offset = path.stat().st_size if path.exists() else 0
        handle = path.open('a')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(map(str, devices)),
               'OMP_NUM_THREADS': str(cfg['cpu_threads']), 'MKL_NUM_THREADS': str(cfg['cpu_threads']),
               'OPENBLAS_NUM_THREADS': str(cfg['cpu_threads']), 'TOKENIZERS_PARALLELISM': 'false',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        worker = {'process': process, 'handle': handle, 'identity': process_info(process.pid), 'stage': stage,
                  'devices': devices, 'heavy': heavy, 'log': str(path), 'log_offset': offset}
        workers[key] = worker
        if worker['identity'] is None:
            raise RuntimeError('Worker exited before process identity could be recorded')
        state['arms'][key] = {'stage': stage, 'status': 'running', 'pid': process.pid, 'argv': argv, 'log': str(path)}
    def cpu_action(action):
        check_hashes(hashes)
        argv = [str(ROOT / '.venv/bin/python'), '-u', EVALUATOR, '--config', str(EXTENSION), action, *subset]
        start('reference' if action == '--prepare-reference' else 'evaluation', action[2:], argv, [])
        key = 'reference' if action == '--prepare-reference' else 'evaluation'
        while workers[key]['process'].poll() is None:
            publish()
            time.sleep(poll_seconds)
        worker = workers.pop(key)
        stop_worker(worker)
        if worker['process'].returncode != 0:
            raise RuntimeError('Reference/evaluation failed: ' + action)
    try:
        state['status'] = 'running'
        publish()
        cpu_action('--prepare-reference')
        while any(index < len(stages) for index in next_stage.values()):
            for arm, worker in list(workers.items()):
                path = summary_path(root, arm, worker['stage'])
                if path.exists():
                    progress = read(path)
                    state['arms'][arm]['progress'] = {k: progress[k] for k in ('status', 'selected_samples', 'processed',
                        'successful', 'failed', 'pending', 'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples') if k in progress}
                if worker['process'].poll() is None:
                    continue
                stop_worker(worker)
                del workers[arm]
                if worker['process'].returncode != 0:
                    raise RuntimeError(f'{arm}/{worker["stage"]} stopped with exit {worker["process"].returncode}')
                if not complete(read(path), positions, worker['stage'] == 'generation'):
                    raise ValueError('Worker exited without a complete terminal summary: ' + arm + '/' + worker['stage'])
                next_stage[arm] += 1
                state['arms'][arm]['status'] = 'completed'
            if not any(w['heavy'] for w in workers.values()):
                guard.release()
            free = free_memory()
            state['free_mib'] = free
            for arm in ('gemma4_12b', 'qwen25_7b'):
                if arm in workers or next_stage[arm] == len(stages):
                    continue
                stage = stages[next_stage[arm]]
                state['arms'][arm] = {'stage': stage, 'status': 'ready'}
                if stage == 'generation' and arm == 'qwen25_7b':
                    if next_stage['gemma4_12b'] == 0:
                        state['arms'][arm]['status'] = 'waiting_for_gemma_generation'
                        continue
                    if not download_ready(root):
                        state['arms'][arm]['status'] = 'waiting_for_download'
                        continue
                devices = cfg['arms'][arm]['generation_devices'] if stage == 'generation' else [cfg['arms'][arm]['physical_gpu']]
                occupied = {device for worker in workers.values() for device in worker['devices']}
                if occupied.intersection(devices):
                    state['arms'][arm]['status'] = 'waiting_for_assigned_gpu'
                    continue
                heavy = stage != 'retrieve'
                minimum = (cfg['gemma_generation_min_free_mib'] if arm == 'gemma4_12b' else cfg['generation_min_free_mib']) if stage == 'generation' else (cfg['retrieval_min_free_mib'] if stage == 'retrieve' else extension['minimum_free_mib'])
                if any(free.get(device, 0) < minimum for device in devices):
                    state['arms'][arm].update(status='waiting_for_gpu', minimum_free_mib=minimum)
                    continue
                # Concurrent retrieval initialization writes a shared model identity file non-atomically.
                if stage == 'retrieve' and any(w['stage'] == 'retrieve' and not _helpers.initialization_done(w) for w in workers.values()):
                    state['arms'][arm]['status'] = 'waiting_for_encoder_initialization'
                    continue
                check_hashes(hashes)
                if heavy:
                    guard.acquire()
                    blockers = guard.active_worker_blockers()
                    if blockers:
                        state['arms'][arm].update(status='waiting_for_original_workers', original_workers=blockers)
                        if not any(w['heavy'] for w in workers.values()):
                            guard.release()
                        continue
                    free = free_memory()
                    if any(free.get(device, 0) < minimum for device in devices):
                        state['arms'][arm].update(status='waiting_for_gpu', minimum_free_mib=minimum)
                        if not any(w['heavy'] for w in workers.values()):
                            guard.release()
                        continue
                if stage == 'generation':
                    script, selected_config, extra = GENERATOR, config_path, []
                else:
                    script, selected_config = DOWNSTREAM, config_path if stage == 'retrieve' else EXTENSION
                    extra = ['--stage', 'retrieve'] if stage == 'retrieve' else ['--stage', 'distilled', '--seed', stage[4:]]
                argv = [str(ROOT / '.venv/bin/python'), '-u', script, '--config', str(selected_config),
                        '--output', str(root), '--model', arm, *extra, *subset]
                start(arm, stage, argv, devices, heavy)
            publish()
            if any(index < len(stages) for index in next_stage.values()):
                time.sleep(poll_seconds)
        guard.release()
        cpu_action('--evaluate')
        reports = evaluation_complete(root, phase, positions, cfg, extension)
        validated = {}
        for arm in cfg['arms']:
            validated[arm] = {}
            for seed in extension['seeds']:
                result = read(summary_path(root, arm, f'seed{seed}'))
                if not complete(result, positions):
                    raise ValueError('Incomplete final scorer summary: ' + arm)
                if phase == 'smoke' and result['successful_samples'] < 1:
                    raise ValueError('Smoke has no valid scorer result: ' + arm)
                validated[arm][str(seed)] = {key: result[key] for key in ('attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')}
        check_hashes(hashes)
        state.update(status='completed', validated_arms=validated, evaluations=reports, finished_at=now())
    except BaseException as error:
        state.update(status='stopped', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        errors = []
        for worker in workers.values():
            try:
                stop_worker(worker)
            except BaseException as error:
                errors.append(str(error))
        if not errors:
            try:
                guard.release()
            except BaseException as error:
                errors.append(str(error))
        state['cleanup_errors'] = errors
        if errors:
            state.update(status='blocked_cleanup', detail='Cleanup could not confirm owned workers stopped and original schedulers restored')
        publish()
        if errors:
            raise RuntimeError('Additional scheduler cleanup failed: ' + '; '.join(errors))


def run(args):
    config_path = args.config.resolve()
    cfg, extension = read(config_path), read(EXTENSION)
    root = ROOT / cfg['output']
    root.mkdir(parents=True, exist_ok=True)
    if (set(cfg['arms']) != {'gemma4_12b', 'qwen25_7b'} or set(extension['arms']) != set(cfg['arms'])
            or extension['seeds'] != [20261203, 20261204] or cfg['expected_samples'] != 2294
            or cfg['arms']['gemma4_12b']['generation_devices'] != [0, 1]
            or cfg['arms']['qwen25_7b']['generation_devices'] != [1]):
        raise ValueError('Additional arm/device/seed scope changed')
    with (root / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = scientific_hashes(config_path, cfg, extension)
        guard = SchedulerGuard(ROOT / cfg['reference_root'], root / 'original_scheduler_identities.json')
        discovered = guard.discover()
        if args.preflight:
            print(json.dumps({'status': 'preflight_passed', 'frozen_files': len(hashes),
                'original_schedulers': {role: {k: identity[k] for k in ('pid', 'starttime', 'state')}
                                        for role, identity in discovered},
                'qwen_download_ready': download_ready(root), 'signals_sent': False, 'gpu_started': False}, indent=2))
            return
        phases = ['smoke', 'full'] if args.phase == 'all' else [args.phase]
        for phase in phases:
            run_phase(phase, config_path, cfg, extension, hashes, guard, min(max(args.poll_seconds, .1), 30))
        save(root / 'queue_status.json', {'status': 'completed', 'phase': phases[-1], 'pid': os.getpid(), 'finished_at': now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--phase', choices=('smoke', 'full', 'all'), required=True)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--preflight', action='store_true', help='Validate files and scheduler identities without signals or GPU work')
    def interrupted(signum, frame):
        raise InterruptedError('Additional controller interrupted by signal ' + str(signum))
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
