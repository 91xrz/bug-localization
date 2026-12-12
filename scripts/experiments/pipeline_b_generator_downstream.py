"""Advance independent B-generator arms while the unchanged controller is paused."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/b_generator_swap_20261204.json'
DISTILLED_CONFIG = ROOT / 'configs/experiments/b_generator_swap_distilled_20261204.json'
RETRIEVE = 'scripts/experiments/run_b_generator_retrieval.py'
DISTILLED = 'scripts/experiments/run_b_generator_distilled.py'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.pipeline.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def parse_stat(raw):
    fields = raw[raw.rindex(')') + 2:].split()
    return {'state': fields[0], 'ppid': int(fields[1]), 'pgrp': int(fields[2]), 'starttime': int(fields[19])}


def process_info(pid):
    try:
        directory = Path('/proc') / str(pid)
        return {'pid': int(pid), **parse_stat((directory / 'stat').read_text()),
                'cmdline': (directory / 'cmdline').read_bytes().replace(b'\0', b' ').decode()}
    except FileNotFoundError:
        return None


def same_process(identity):
    current = process_info(identity['pid'])
    if current is not None and current['starttime'] != identity['starttime']:
        raise RuntimeError('PID reused: ' + str(identity['pid']))
    return current


def alive(identity):
    current = same_process(identity)
    return current is not None and current['state'] not in ('Z', 'X')


def checked_signal(identity, number):
    # pidfd binds signals to one process even if a numeric PID is recycled.
    descriptor = os.pidfd_open(identity['pid'])
    try:
        current = same_process(identity)
        if current is None or current['state'] in ('Z', 'X'):
            raise ProcessLookupError(identity['pid'])
        signal.pidfd_send_signal(descriptor, number)
    finally:
        os.close(descriptor)


def capture(pid, expected):
    identity = process_info(pid)
    if identity is None or identity['state'] in ('Z', 'X'):
        raise ValueError('Required process is not live: ' + str(pid))
    if expected not in identity['cmdline']:
        raise ValueError('Unexpected process command: ' + identity['cmdline'])
    return identity


def assert_saved_identity(identity, saved):
    if identity['pid'] != saved['pid'] or identity['starttime'] != parse_stat(saved['stat'])['starttime']:
        raise ValueError('Handoff process identity changed')


def complete(summary, expected, generation=False):
    processed = 'processed' if generation else 'attempted_samples'
    success = 'successful' if generation else 'successful_samples'
    failed = 'failed' if generation else 'failed_samples'
    pending = 'pending' if generation else 'pending_samples'
    positions = summary.get('requested_positions', summary.get('positions'))
    return (summary.get('status') == 'completed' and summary.get('selected_samples') == expected
            and summary.get(processed) == expected and summary.get(pending) == 0
            and summary.get(success, -1) + summary.get(failed, -1) == expected
            and positions == list(range(1, expected + 1)))


def verify_frozen(root, config, distilled):
    full = read(root / 'full/protocol.json')
    smoke = read(root / 'smoke/status.json')
    hashes = full['files_sha256']
    if full['phase'] != 'full' or full['positions'] is not None or smoke.get('status') != 'completed':
        raise ValueError('Full protocol or completed smoke missing')
    if smoke['files_sha256'] != hashes or read(root / 'smoke/protocol.json')['files_sha256'] != hashes:
        raise ValueError('Smoke/full frozen hashes differ')
    for path, expected in hashes.items():
        if sha(path) != expected:
            raise ValueError('Frozen file changed: ' + path)
    for arm in config['arms']:
        for seed in distilled['seeds']:
            result = smoke['validated_arms'][arm][str(seed)]
            if result['attempted_samples'] != 3 or result['pending_samples'] != 0 or result['successful_samples'] < 1:
                raise ValueError('Incomplete smoke: ' + arm)
    if len(read(root / 'selection.json')['samples']) != config['expected_samples']:
        raise ValueError('Selection size changed')
    if set(config['arms']) != set(distilled['arms']):
        raise ValueError('Arm identities differ')
    if len({v['physical_gpu'] for v in config['arms'].values()}) != len(config['arms']):
        raise ValueError('Each arm requires a distinct GPU')
    return hashes


def free_memory():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in (line.split(',') for line in raw.splitlines())}


def initialization_done(worker):
    if worker.get('encoder_initialized'):
        return True
    path = Path(worker['log'])
    if not path.exists():
        return False
    with path.open('rb') as stream:
        stream.seek(worker['log_offset'])
        found = b'Encoded 1/1 new texts' in stream.read()
    if found:
        worker['encoder_initialized'] = True
    return found


def stop_worker(worker):
    identity = worker['identity']
    if alive(identity):
        checked_signal(identity, signal.SIGTERM)
        deadline = time.monotonic() + 30
        while alive(identity) and time.monotonic() < deadline:
            time.sleep(.2)
        if alive(identity):
            checked_signal(identity, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while alive(identity) and time.monotonic() < deadline:
            time.sleep(.1)
        if alive(identity):
            raise RuntimeError('Worker did not stop: ' + str(identity['pid']))
    if worker.get('process') is not None:
        worker['process'].wait(timeout=5)
    if worker.get('handle') is not None:
        worker['handle'].close()


def pairs(values):
    result = {}
    for value in values:
        arm, raw = value.split('=', 1)
        if arm in result:
            raise ValueError('Duplicate process arm: ' + arm)
        result[arm] = int(raw)
    return result


def run(args):
    config_path = args.config.resolve()
    config, distilled = read(config_path), read(DISTILLED_CONFIG)
    root = ROOT / config['output']
    folder = root / 'full'
    expected, arms = config['expected_samples'], list(config['arms'])
    handoff = read(args.handoff) if args.handoff else None
    controller_pid = args.controller_pid or (handoff or {}).get('controller', {}).get('pid')
    queue_pid = args.queue_pid or (handoff or {}).get('old_queue_status', {}).get('pid')
    generation_pids = pairs(args.generation_pid)
    adopted_pids = pairs(args.adopt_retrieval)
    if handoff:
        item = handoff.get('continuing_generation')
        if item:
            arm = item['cmdline'].split('--model ', 1)[1].split()[0]
            generation_pids.setdefault(arm, item['pid'])
        item = handoff.get('qwen_retrieval')
        if item:
            adopted_pids.setdefault('qwen25coder7b', item['pid'])
    with (root / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = capture(controller_pid, 'control_b_generator_swap.py --phase full')
        queue = capture(queue_pid, 'launch_b_generator_swap.py')
        if controller['ppid'] != queue['pid']:
            raise ValueError('Controller is not the queued child')
        if handoff:
            assert_saved_identity(controller, handoff['controller'])
        workers, generations, suspended = {}, {}, False
        state = {'pid': os.getpid(), 'started_at': now(), 'status': 'starting', 'controller': controller,
                 'queue': queue, 'implementation_sha256': sha(__file__), 'arms': {arm: {'stage': 'generation'} for arm in arms}}
        def publish(overlay=True):
            state['updated_at'] = now()
            save(folder / 'pipeline_status.json', state)
            if overlay:
                for path in (folder / 'status.json', root / 'queue_status.json'):
                    old = read(path)
                    old['pipeline'] = state
                    save(path, old)
        try:
            # Establish ownership before validation, so a pre-paused handoff is always resumed on error.
            suspended = True
            if controller['state'] not in ('T', 't'):
                checked_signal(controller, signal.SIGSTOP)
            deadline = time.monotonic() + 5
            while same_process(controller)['state'] not in ('T', 't'):
                if time.monotonic() > deadline:
                    raise RuntimeError('Controller did not stop')
                time.sleep(.05)
            old = read(folder / 'status.json')
            if old['pid'] != controller['pid'] or old['stage'] != 'generation':
                raise ValueError('Only the generation barrier can be adopted')
            # Adopt processes before remaining checks: error cleanup must release their GPUs before master resumes.
            for arm, pid in adopted_pids.items():
                if arm not in arms:
                    raise ValueError('Unknown adopted arm')
                identity = capture(pid, RETRIEVE)
                if ('--stage retrieve' not in identity['cmdline'] or '--model ' + arm not in identity['cmdline']
                        or '--positions' in identity['cmdline'] or str(config_path) not in identity['cmdline']
                        or str(root) not in identity['cmdline']):
                    raise ValueError('Adopted retrieval command scope differs')
                saved = handoff.get('qwen_retrieval') if handoff and arm == 'qwen25coder7b' else None
                if saved:
                    assert_saved_identity(identity, saved)
                path = folder / f'pipeline_retrieval_{arm}.log'
                workers[arm] = {'identity': identity, 'stage': 'retrieval', 'log': str(path),
                                'log_offset': saved.get('log_offset', 0) if saved else 0, 'adopted': True}
                state['arms'][arm] = {'stage': 'retrieval', 'pid': pid, 'adopted': True}
            state['files_sha256'] = verify_frozen(root, config, distilled)
            for arm, pid in generation_pids.items():
                identity = capture(pid, 'run_b_generator_generate.py')
                if arm not in arms or '--model ' + arm not in identity['cmdline'] or identity['ppid'] != controller['pid']:
                    raise ValueError('Generation process identity differs')
                if handoff and handoff.get('continuing_generation', {}).get('pid') == pid:
                    assert_saved_identity(identity, handoff['continuing_generation'])
                generations[arm] = identity
            state['generations'] = generations
            state['status'] = 'running'
            stages = ['retrieval'] + [f'seed{seed}' for seed in distilled['seeds']]
            next_stage = {arm: 0 for arm in arms}
            def summary_path(arm, stage):
                return root / arm / ('retrieval/summary.json' if stage == 'retrieval' else f'distilled/{stage}/summary.json')
            def progress(arm, stage):
                path = root / arm / 'generation_status.json' if stage == 'generation' else summary_path(arm, stage)
                value = read(path) if path.exists() else {}
                return {k: v for k, v in value.items() if k in ('status', 'selected_samples', 'processed', 'successful', 'failed', 'pending',
                    'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')}
            while any(next_stage[arm] < len(stages) for arm in arms):
                if not alive(controller) or same_process(controller)['state'] not in ('T', 't') or not alive(queue):
                    raise RuntimeError('Original controller/queue no longer safely paused')
                free = free_memory()
                state['free_mib'] = free
                for arm in arms:
                    if next_stage[arm] >= len(stages):
                        continue
                    if arm in workers:
                        worker = workers[arm]
                        process = worker.get('process')
                        ended = process.poll() is not None if process else not alive(worker['identity'])
                        state['arms'][arm]['progress'] = progress(arm, worker['stage'])
                        if not ended:
                            continue
                        if process and process.returncode != 0:
                            raise RuntimeError(f'{arm}/{worker["stage"]} exit {process.returncode}')
                        result = read(summary_path(arm, worker['stage']))
                        if not complete(result, expected):
                            raise RuntimeError(f'{arm}/{worker["stage"]} ended without all terminal results')
                        stop_worker(worker)
                        del workers[arm]
                        next_stage[arm] += 1
                        state['arms'][arm] = {'stage': 'completed' if next_stage[arm] == len(stages) else stages[next_stage[arm]], 'status': 'ready'}
                        if next_stage[arm] == len(stages):
                            continue
                    generation = read(root / arm / 'generation_status.json')
                    identity = generations.get(arm)
                    if identity and alive(identity):
                        state['arms'][arm] = {'stage': 'generation', 'progress': progress(arm, 'generation')}
                        continue
                    if not complete(generation, expected, generation=True):
                        raise RuntimeError('Generation exited incomplete: ' + arm)
                    stage = stages[next_stage[arm]]
                    minimum = config['retrieval_min_free_mib'] if stage == 'retrieval' else distilled['minimum_free_mib']
                    gpu = config['arms'][arm]['physical_gpu']
                    if free.get(gpu, 0) < minimum:
                        state['arms'][arm] = {'stage': stage, 'status': 'waiting_for_gpu', 'minimum_free_mib': minimum}
                        continue
                    if stage == 'retrieval' and any(w['stage'] == 'retrieval' and not initialization_done(w) for w in workers.values()):
                        state['arms'][arm] = {'stage': stage, 'status': 'waiting_for_other_encoder_initialization'}
                        continue
                    verify_frozen(root, config, distilled)
                    script = RETRIEVE if stage == 'retrieval' else DISTILLED
                    options = ['--stage', 'retrieve'] if stage == 'retrieval' else ['--seed', stage[4:]]
                    selected_config = config_path if stage == 'retrieval' else DISTILLED_CONFIG
                    argv = [str(ROOT / '.venv/bin/python'), '-u', script, '--config', str(selected_config), '--output', str(root), '--model', arm, *options]
                    path = folder / f'pipeline_{stage}_{arm}.log'
                    offset = path.stat().st_size if path.exists() else 0
                    handle = path.open('a')
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': str(config['cpu_threads']),
                           'MKL_NUM_THREADS': str(config['cpu_threads']), 'OPENBLAS_NUM_THREADS': str(config['cpu_threads']),
                           'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
                    process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    workers[arm] = {'identity': capture(process.pid, script), 'process': process, 'handle': handle,
                                    'stage': stage, 'log': str(path), 'log_offset': offset, 'adopted': False}
                    state['arms'][arm] = {'stage': stage, 'status': 'running', 'pid': process.pid, 'argv': argv, 'log': str(path)}
                publish()
                if any(next_stage[arm] < len(stages) for arm in arms):
                    time.sleep(min(args.poll_seconds, 30))
            verify_frozen(root, config, distilled)
            state.update(status='completed', finished_at=now(), detail='All downstream stages complete; original controller resumes full frozen checks and final evaluation')
        except BaseException as error:
            state.update(status='stopped', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            raise
        finally:
            # Never signal any generation process. Stop only explicitly adopted/created downstream workers.
            cleanup_errors = []
            for worker in workers.values():
                try:
                    stop_worker(worker)
                except BaseException as error:
                    cleanup_errors.append(str(error))
            state['cleanup_errors'] = cleanup_errors
            state['controller_resume_requested'] = suspended and not cleanup_errors
            try:
                publish()
            finally:
                if suspended and not cleanup_errors:
                    checked_signal(controller, signal.SIGCONT)
                    state['controller_resumed_at'] = now()
                elif cleanup_errors:
                    state['status'] = 'blocked_cleanup'
                    state['detail'] = 'Controller remains paused because a downstream worker could not be confirmed stopped'
                publish(overlay=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--handoff', type=Path)
    parser.add_argument('--controller-pid', type=int)
    parser.add_argument('--queue-pid', type=int)
    parser.add_argument('--generation-pid', action='append', default=[], metavar='ARM=PID')
    parser.add_argument('--adopt-retrieval', action='append', default=[], metavar='ARM=PID')
    parser.add_argument('--poll-seconds', type=float, default=10)
    def interrupted(signum, frame):
        raise InterruptedError('Pipeline interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
