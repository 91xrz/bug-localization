"""Run the two declared longer-context trials when their GPUs become available."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json

OUT = ROOT / 'results/head_distillation/20261128_v1'


def main():
    plan = json.loads((OUT / 'additional_trials_plan.json').read_text())
    pending = plan['trials'].copy()
    active, finished, logs = {}, [], []
    while pending or active:
        initial = json.loads((OUT / 'controller_status.json').read_text())
        occupied = set(initial.get('active', {})) if initial['stage'] != 'accuracy_trials_completed' else set()
        for trial in pending.copy():
            gpu = trial['gpu']
            if str(gpu) in occupied or gpu in active:
                continue
            if gpu == 1 and not (OUT / 'test_baseline_verification.json').exists():
                continue
            command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/experiments/run_head_distillation.py'),
                       'train', '--name', trial['name'], '--arm', trial['arm'], '--device', f'cuda:{gpu}',
                       '--lr', str(trial['lr']), '--epochs', str(trial['epochs']), '--limit', str(trial['limit'])]
            log = (OUT / (trial['name'] + '.log')).open('a')
            logs.append(log)
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = {'proc': proc, 'name': trial['name'], 'command': command, 'started_unix': time.time()}
            pending.remove(trial)
            print('started', trial['name'], 'GPU', gpu, 'pid', proc.pid, flush=True)
        for gpu, record in list(active.items()):
            code = record['proc'].poll()
            if code is not None:
                finished.append({'name': record['name'], 'returncode': code, 'seconds': time.time() - record['started_unix']})
                del active[gpu]
                if code:
                    raise RuntimeError('Extension trial failed: ' + record['name'])
                print('completed', record['name'], flush=True)
        write_json(OUT / 'extension_status.json', {'stage': 'running' if active or pending else 'completed',
                   'pending': pending, 'finished': finished,
                   'active': {str(g): {k: v for k, v in r.items() if k != 'proc'} | {'pid': r['proc'].pid} for g, r in active.items()},
                   'updated_unix': time.time()})
        if active or pending:
            time.sleep(5)
    for log in logs:
        log.close()


if __name__ == '__main__':
    main()
