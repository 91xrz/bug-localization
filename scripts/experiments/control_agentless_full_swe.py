"""Audit smoke6, then run/audit Agentless full2294 under the same protocol."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.batch import write_json
from bug_localization.agentless_runtime import validate_gpu_policy


def control(output, config):
    pause = PROJECT / 'results/agentless/PAUSED_BY_USER.json'
    if pause.exists():
        raise RuntimeError('Agentless is paused by the user; do not resume automatically. Future experiments require GPU inference.')
    settings = json.loads((PROJECT / config).read_text())
    server = json.loads((PROJECT / settings['server_manifest']).read_text())
    validate_gpu_policy(server, settings['embedding'])
    root = (PROJECT / output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    python = str(PROJECT / '.venv/bin/python')
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    smoke, full = root / 'smoke6', root / 'full2294'
    state = {'pid': os.getpid(), 'output': str(root), 'configuration': str(config),
             'started_at': datetime.now(timezone.utc).isoformat()}

    def stage(name, args):
        state.update(status='running', stage=name, command=args,
                     updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'controller_status.json', state)
        print('Agentless stage:', name, flush=True)
        with (root / f'{name}.log').open('a') as log:
            process = subprocess.Popen(args, cwd=PROJECT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            state['worker_pid'] = process.pid
            write_json(root / 'controller_status.json', state)
            code = process.wait()
        if code:
            raise RuntimeError(f'{name} exited with code {code}; see {root / (name + ".log")}')

    try:
        stage('smoke', [python, '-u', 'scripts/retrieval/run_agentless.py', '--config', str(config),
                        '--output', str(smoke), '--smoke'])
        stage('smoke_audit', [python, 'scripts/analysis/audit_agentless.py', '--run', str(smoke)])
        verified = json.loads((smoke / 'verification.json').read_text())
        if (verified['status'] != 'passed' or not verified['complete'] or
                verified['successful'] != 6 or verified['failed'] or verified['pending']):
            raise RuntimeError('Smoke did not pass all six cases; full run not launched')
        stage('full', [python, '-u', 'scripts/retrieval/run_agentless.py', '--config', str(config),
                       '--output', str(full), '--smoke-run', str(smoke)])
        stage('full_audit', [python, 'scripts/analysis/audit_agentless.py', '--run', str(full)])
        state.update(status='completed', stage='completed', updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'controller_status.json', state)
    except Exception as error:
        state.update(status='stopped', error=str(error), traceback=traceback.format_exc(),
                     updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'controller_status.json', state)
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/agentless/20261209_gpu_v2'))
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/agentless_full_swe_20261209_gpu.json'))
    arguments = parser.parse_args()
    control(arguments.output, arguments.config)
