"""Persistently run and independently audit one frozen LocAgent SWE2294 batch."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.locagent_full import digest, write_json, read


def stop_owned_server(config, reason):
    folder = (PROJECT / config['server_manifest']).parent
    info = read(folder / 'server_process.json')
    cmdline = Path('/proc') / str(info['pid']) / 'cmdline'
    if cmdline.exists():
        actual = cmdline.read_bytes().rstrip(b'\0').decode().split('\0')
        if actual != info['command'] or 'locagent-qwen2.5-coder-7b-cl-q4km' not in actual:
            raise ValueError('Refusing to stop a process that is not this LocAgent service')
        os.kill(info['pid'], signal.SIGTERM)
    write_json(folder / 'stopped.json', {'pid': info['pid'], 'reason': reason,
               'stopped_at': datetime.now(timezone.utc).isoformat()})


def check_smoke(config):
    audit_path = PROJECT / config['smoke_audit']
    audited, original = read(audit_path), read(audit_path.parent / 'manifest.json')
    if audited['status'] != 'passed' or not audited['smoke_passed']:
        raise ValueError('LocAgent requires the independently verified completed smoke')
    settings = ('num_samples', 'max_steps', 'temperature', 'seed', 'max_context_tokens', 'max_new_tokens')
    if any(config[key] != original['config'][key] for key in settings):
        raise ValueError('Full inference protocol differs from the verified smoke')
    server = read(PROJECT / config['server_manifest'])
    if server['gguf_sha256'] != audited['model']['gguf_sha256']:
        raise ValueError('Full model differs from verified author 7B smoke model')


def control(config_path, output, server_manifest=None):
    root = (PROJECT / output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(PROJECT / config_path)
    if server_manifest:
        config['server_manifest'] = str(server_manifest)
    state = {'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(),
             'config_path': str(config_path), 'output': str(root), 'worker_pid': None}
    process = None
    def stop_signal(signum, frame):
        raise InterruptedError('LocAgent controller received stop signal')
    previous_handler = signal.signal(signal.SIGTERM, stop_signal)
    def status(**fields):
        state.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'controller_status.json', state)
    def stage(name, command, allowed_codes):
        nonlocal process
        status(status='running', stage=name, command=command, worker_pid=None)
        env = dict(os.environ, PYTHONHASHSEED='0', TOKENIZERS_PARALLELISM='false',
                   OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', LITELLM_LOCAL_MODEL_COST_MAP='True')
        with (root / f'{name}.log').open('a') as log:
            process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
            status(worker_pid=process.pid)
            while True:
                try:
                    code = process.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    progress_path = root / 'run' / 'summary.json'
                    progress = read(progress_path) if progress_path.exists() else {}
                    status(progress={key: progress[key] for key in
                           ('status', 'selected_samples', 'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples', 'active')
                           if key in progress})
        if code not in allowed_codes:
            raise RuntimeError(f'{name} exited {code}; inspect {root / (name + ".log")}')
        return code
    try:
        check_smoke(config)
        plan = {'config': {k: v for k, v in config.items() if k != 'server_manifest'},
                'stages': ['full2294', 'independent_audit'], 'seeds': [42],
                'instances': 2294, 'trajectories_per_instance': 2,
                'resume': 'Skip audited terminal cases; replay committed responses for pending cases',
                'failure_policy': 'Model failures count zero in denominator2294; infrastructure stops pending'}
        if (root / 'run_plan.json').exists() and read(root / 'run_plan.json') != plan:
            raise ValueError('Frozen controller plan changed')
        write_json(root / 'run_plan.json', plan)
        status(plan_sha256=digest(plan))
        python = str(PROJECT / '.venv/bin/python')
        command = [python, '-u', 'scripts/retrieval/run_locagent_full.py', '--config', str(config_path), '--output', str(root / 'run')]
        if server_manifest:
            command.extend(['--server-manifest', str(server_manifest)])
        stage('full2294', command, {0, 3})
        summary = read(root / 'run' / 'summary.json')
        if summary['pending_samples'] or summary['attempted_samples'] != 2294 or summary['metrics'] is None:
            raise ValueError('Full runner returned without complete denominator/metrics')
        stage('independent_audit', [python, '-u', 'scripts/analysis/audit_locagent_full.py', '--run-dir', str(root / 'run')], {0})
        verified = read(root / 'run' / 'audit.json')
        if verified['status'] != 'passed' or not verified['full_run_complete']:
            raise ValueError('Full independent audit is incomplete')
        write_json(root / 'summary.json', {**summary, 'audit_status': 'passed', 'audit': str(root / 'run' / 'audit.json')})
        stop_owned_server(config, 'Completed LocAgent SWE2294 and independent audit')
        status(status='completed', stage='completed', worker_pid=None, progress=summary)
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        status(status='stopped', error=str(error), traceback=traceback.format_exc())
        # Keep the service available for inspection/resume; only normal completion releases it.
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/locagent_full_swe_20261211.json'))
    parser.add_argument('--output', type=Path, default=Path('results/locagent/20261211_full_swe'))
    parser.add_argument('--server-manifest', type=Path)
    args = parser.parse_args()
    control(args.config, args.output, args.server_manifest)
