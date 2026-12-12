"""Run the initial three accuracy trials on the two available GPUs."""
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
    queue = [('supervised_v1', 'supervised'), ('distill_raw_v1', 'distill_raw'), ('distill_guarded_v1', 'distill_guarded')]
    active, finished = {}, []
    logs = []
    try:
        while queue or active:
            for gpu in (0, 1):
                if gpu in active or not queue:
                    continue
                name, arm = queue.pop(0)
                if (OUT / 'trials' / name).exists():
                    raise FileExistsError('Refuse to overwrite trial ' + name)
                command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/experiments/run_head_distillation.py'),
                           'train', '--name', name, '--arm', arm, '--device', f'cuda:{gpu}']
                log = (OUT / (name + '.log')).open('a')
                logs.append(log)
                proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = {'proc': proc, 'name': name, 'command': command, 'started_unix': time.time()}
                print('started', name, 'GPU', gpu, 'pid', proc.pid, flush=True)
            write_json(OUT / 'controller_status.json', {'stage': 'accuracy_trials', 'pending': queue, 'finished': finished,
                       'active': {str(g): {k: v for k, v in r.items() if k != 'proc'} | {'pid': r['proc'].pid} for g, r in active.items()},
                       'updated_unix': time.time()})
            for gpu, record in list(active.items()):
                code = record['proc'].poll()
                if code is None:
                    continue
                finished.append({'name': record['name'], 'returncode': code, 'seconds': time.time() - record['started_unix']})
                del active[gpu]
                if code:
                    raise RuntimeError('Training trial failed: ' + record['name'])
                print('completed', record['name'], flush=True)
            if queue or active:
                time.sleep(5)
        write_json(OUT / 'controller_status.json', {'stage': 'accuracy_trials_completed', 'finished': finished, 'updated_unix': time.time()})
    except BaseException as exc:
        write_json(OUT / 'controller_error.json', {'error': repr(exc), 'updated_unix': time.time()})
        raise
    finally:
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
