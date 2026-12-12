"""Own model services and run the frozen GHRB replicas with durable status."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.snapshot import sha256_file

PYTHON = str(ROOT / '.venv/bin/python')
SERVER = ROOT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
MODEL7 = 'models/RRL-Qwen2.5-Coder-7B-GGUF/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf'
CONFIGS = {name: ROOT / f'configs/experiments/{name}_full_ghrb_20261203.json'
           for name in ('rrl', 'igsil', 'blagent')}
CONFIGS['blagent'] = ROOT / 'configs/experiments/blagent_ghrb_full_20261203.json'
RUNNERS = {
    'rrl': 'scripts/experiments/run_rrl_ghrb.py',
    'igsil': 'scripts/retrieval/run_igsil_ghrb.py',
    'blagent': 'scripts/experiments/run_blagent_ghrb.py',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def validate_execution_scope(root, phase, methods=None):
    scope = root / 'execution_scope.json'
    if phase == 'full':
        value = read(scope) if scope.exists() else {}
        if (value.get('full_run_authorized') is not True or value.get('dataset') != 'ghrb_formatted'
                or value.get('reports_per_method') != 134
                or not set(methods or []).issubset(value.get('methods', []))):
            raise ValueError('Full GHRB authorization is missing or does not match 134 reports/methods')


def require_matching_smoke_gate(gates, required_hashes, method):
    # A single completed smoke protocol must match the entire current method.
    # Different old runs cannot supply a separate matching file each.
    if not any(all(gate.get('files_sha256', {}).get(name) == checksum
                   for name, checksum in required_hashes.items()) for gate in gates):
        raise ValueError('Method/shared protocol changed after smoke: ' + method)


def stop(process):
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=20)


def service_spec(method):
    if method in ('rrl', 'igsil'):
        port, context, gpu, alias = ((8097, 16384, '0', 'rrl-local-7b') if method == 'rrl'
                                    else (8098, 32768, '1', 'igsil-qwen25-coder-7b'))
        argv = [str(SERVER), '-m', MODEL7, '--host', '127.0.0.1', '--port', str(port),
                '--alias', alias, '-c', str(context), '-np', '1', '-t', '8', '-ngl', '99']
        return argv, gpu, port
    argv = [str(SERVER), '-m', 'models/BLAgent-Qwen3-8B-BF16/Qwen3-8B-BF16.gguf',
            '--alias', 'blagent-qwen3-8b-bf16', '--host', '127.0.0.1', '--port', '8099',
            '-c', '65536', '-np', '2', '-ngl', '99', '--split-mode', 'layer',
            '-b', '1024', '-ub', '128', '-fa', 'off', '--cache-type-k', 'f16',
            '--cache-type-v', 'f16', '--cont-batching', '--no-context-shift',
            '--cache-ram', '1024', '-t', '8', '--tensor-split', '2,1']
    return argv, '0,1', 8099


def client_spec(method, output, root, phase):
    argv = [PYTHON, '-u', RUNNERS[method]]
    if method == 'blagent':
        argv += ['run']
    config = CONFIGS[method]
    if method == 'blagent' and phase == 'smoke':
        config = ROOT / 'configs/experiments/blagent_ghrb_smoke_20261203.json'
    argv += ['--config', str(config), '--output', str(output)]
    if phase == 'smoke':
        if method != 'blagent':
            argv += ['--selection', str(root / 'smoke_selection.json')]
    elif method == 'blagent':
        argv += ['--gate', str(root / 'smoke/blagent')]
    return argv


def terminal_summary(path, selection):
    expected = len(selection['samples'])
    result = read(path)
    if (result.get('attempted_samples') != expected or result.get('pending_samples') != 0
            or result.get('selected_samples') != expected
            or result.get('status') not in ('completed', 'completed_with_failures')):
        raise ValueError('Runner did not finish the frozen selection: ' + str(path))
    if result['successful_samples'] + result['failed_samples'] != expected:
        raise ValueError('Inconsistent completion counts: ' + str(path))
    records = read(path.parent / 'samples.json')
    keys = ('repository', 'issue_id', 'before_fix_sha')
    identity = lambda row: (row['dataset_row'], tuple(row[key] for key in keys))
    if (len(records) != expected or len({row['dataset_row'] for row in records}) != expected
            or {identity(row) for row in records} != {identity(row) for row in selection['samples']}):
        raise ValueError('Completed results do not match the shared selection: ' + str(path))
    if sum(row['status'] == 'ok' for row in records) != result['successful_samples']:
        raise ValueError('Completion status disagrees with saved records')
    if expected == 134 and read(path.parent / 'selection.json')['selection_sha256'] != selection['selection_sha256']:
        raise ValueError('Full run selection checksum differs')
    return result


def run(args):
    root = args.output.resolve()
    validate_execution_scope(root, args.phase, args.methods)
    folder = root / 'smoke_launch' / '-'.join(args.methods) if args.phase == 'smoke' else root / 'launch'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (root / '.controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    groups = [[m for m in ('rrl', 'igsil') if m in args.methods]]
    if 'blagent' in args.methods:
        groups.append(['blagent'])
    groups = [group for group in groups if group]
    selection = read(root / ('smoke_selection.json' if args.phase == 'smoke' else 'selection.json'))
    expected = len(selection['samples'])
    if expected != (3 if args.phase == 'smoke' else 134):
        raise ValueError('Require the common GHRB smoke3/full134 selection before launching services')
    frozen = [Path(__file__), root / 'selection.json', root / 'smoke_selection.json', root / 'protocol.json', root / 'execution_scope.json', SERVER,
              ROOT / 'src/bug_localization/ghrb_inputs.py',
              ROOT / 'configs/retrieval/ghrb/bm25.json',
              ROOT / 'datasets/GHRB_sources/repository_aliases.json',
              root / 'source_preflight.json',
              ROOT / 'scripts/analysis/audit_bench4bl_external.py']
    shared_frozen = list(frozen)
    for method in args.methods:
        frozen.extend([CONFIGS[method], ROOT / RUNNERS[method], ROOT / f'src/bug_localization/{method}_ghrb.py'])
        if method == 'blagent':
            frozen.append(ROOT / 'configs/experiments/blagent_ghrb_smoke_20261203.json')
    hashes = {str(path): sha256_file(path) for path in frozen}
    protocol = {'phase': args.phase, 'methods': args.methods, 'expected_per_method': expected,
                'files_sha256': hashes, 'groups': groups,
                'scope': 'External replicas only; our C/capacity/distillation runs remain deferred'}
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json') != protocol:
        raise ValueError('Controller protocol changed; preserve this run and use a new output')
    write_json(folder / 'protocol.json', protocol)
    state = {'status': 'starting', 'pid': os.getpid(), 'phase': args.phase, 'methods': {}, 'started_at': now()}

    def status(**extra):
        state.update(extra, updated_at=now())
        write_json(folder / 'status.json', state)

    def check_frozen():
        for name, checksum in hashes.items():
            if sha256_file(Path(name)) != checksum:
                raise ValueError('Frozen input/implementation changed: ' + name)

    def wait_resources(group):
        requirements = {0: 21500, 1: 13000} if group == ['blagent'] else {
            int(service_spec(m)[1]): 10000 for m in group}
        while True:
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                           '--format=csv,noheader,nounits'], text=True)
            free = {int(a): int(b) for a, b in (line.split(',') for line in raw.splitlines())}
            if all(free.get(gpu, 0) >= needed for gpu, needed in requirements.items()):
                return
            status(status='waiting_for_gpus', active_group=group, free_mib=free, required_mib=requirements)
            time.sleep(20)

    status()
    try:
        if args.phase == 'full':
            subprocess.run([PYTHON, 'scripts/analysis/audit_bench4bl_external.py',
                '--run', str(root), '--phase', 'smoke', '--dataset', 'ghrb_formatted',
                '--methods', *args.methods], cwd=ROOT, check=True)
            smoke_selection = read(root / 'smoke_selection.json')
            for method in args.methods:
                summary = terminal_summary(root / 'smoke' / method / 'summary.json', smoke_selection)
                if summary['failed_samples']:
                    raise ValueError('Review smoke method failures before launching full: ' + method)
                gates = [read(path) for path in (root / 'smoke_launch').glob('*/protocol.json')
                         if method in read(path).get('methods', [])]
                if not gates:
                    raise ValueError('Missing frozen smoke launch evidence: ' + method)
                required = [*shared_frozen, CONFIGS[method], ROOT / RUNNERS[method],
                            ROOT / f'src/bug_localization/{method}_ghrb.py']
                if method == 'blagent':
                    required.append(ROOT / 'configs/experiments/blagent_ghrb_smoke_20261203.json')
                require_matching_smoke_gate(gates, {str(path): hashes[str(path)] for path in required}, method)
        for group in groups:
            check_frozen()
            wait_resources(group)
            processes, handles = {}, []
            try:
                for method in group:
                    destination = root / ('smoke/' + method if args.phase == 'smoke' else method)
                    argv, gpu, port = service_spec(method)
                    with socket.socket() as probe:
                        probe.bind(('127.0.0.1', port))
                    log = (folder / f'{method}_server.log').open('a'); handles.append(log)
                    server = subprocess.Popen(argv, cwd=ROOT, start_new_session=True,
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu}, stdout=log, stderr=subprocess.STDOUT)
                    processes[method] = {'server': server, 'client': None, 'output': destination}
                    state['methods'][method] = {'status': 'loading_model', 'server_pid': server.pid,
                                                'output': str(destination), 'physical_gpus': gpu}
                    status(status='loading_models', active_group=group)
                    write_json(folder / f'{method}_service.json', {'argv': argv, 'pid': server.pid,
                                'physical_gpus': gpu, 'started_at': now()})
                for method in group:
                    current = processes[method]
                    port = service_spec(method)[2]
                    for _ in range(300):
                        if current['server'].poll() is not None:
                            raise RuntimeError(method + ' model service exited during startup')
                        try:
                            with urllib.request.urlopen(f'http://127.0.0.1:{port}/props', timeout=2) as response:
                                props = json.load(response)
                            break
                        except (OSError, ValueError):
                            time.sleep(1)
                    else:
                        raise TimeoutError(method + ' model service failed to become ready')
                    write_json(folder / f'{method}_service_properties.json', props)
                    argv = client_spec(method, current['output'], root, args.phase)
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1' if method == 'blagent' else '',
                           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                           'TOKENIZERS_PARALLELISM': 'false'}
                    log = (folder / f'{method}_run.log').open('a'); handles.append(log)
                    current['client'] = subprocess.Popen(argv, cwd=ROOT, start_new_session=True,
                        env=env, stdout=log, stderr=subprocess.STDOUT)
                    state['methods'][method].update(status='running', client_pid=current['client'].pid, client_argv=argv)
                    status(status='running')
                pending = set(group)
                while pending:
                    for method in list(pending):
                        current = processes[method]
                        if current['client'].poll() is None:
                            if current['server'].poll() is not None:
                                raise RuntimeError(method + ' service died; stopping clients with unattempted cases pending')
                            path = current['output'] / 'summary.json'
                            if path.exists():
                                summary = read(path)
                                state['methods'][method].update({key: summary[key] for key in (
                                    'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples') if key in summary})
                        else:
                            summary = terminal_summary(current['output'] / 'summary.json', selection)
                            if current['client'].returncode not in (0, 1):
                                raise RuntimeError(method + ' exited unexpectedly')
                            state['methods'][method].update(status='completed_with_failures' if summary['failed_samples'] else 'completed',
                                attempted_samples=expected, successful_samples=summary['successful_samples'],
                                failed_samples=summary['failed_samples'], pending_samples=0, finished_at=now())
                            stop(current['server'])
                            pending.remove(method)
                    status(status='running' if pending else 'group_completed')
                    if pending:
                        time.sleep(15)
            finally:
                for item in processes.values():
                    stop(item['client'])
                    stop(item['server'])
                for handle in handles:
                    handle.close()
        check_frozen()
        subprocess.run([PYTHON, 'scripts/analysis/audit_bench4bl_external.py',
            '--run', str(root), '--phase', args.phase, '--dataset', 'ghrb_formatted',
            '--methods', *args.methods], cwd=ROOT, check=True)
        status(status='completed_with_failures' if any(item.get('failed_samples', 0)
                    for item in state['methods'].values()) else 'completed')
    except BaseException as error:
        status(status='stopped', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/ghrb_external/20261203_v1')
    parser.add_argument('--phase', choices=('smoke', 'full'), required=True)
    parser.add_argument('--methods', nargs='+', choices=('rrl', 'igsil', 'blagent'), default=['rrl', 'igsil', 'blagent'])
    def interrupted(signum, frame):
        raise InterruptedError('Controller interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    run(parser.parse_args())
