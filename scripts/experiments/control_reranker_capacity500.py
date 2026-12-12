"""Run the frozen three-model comparison and audit all results on completion."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reranker_capacity/20261202_fixed500')
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / 'protocol.json').is_file():
        raise ValueError('Prepare and freeze the experiment before starting workers')
    logs = out / 'logs'
    logs.mkdir(exist_ok=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        state = {'stage': 'running', 'pid': os.getpid(), 'started_unix': time.time(),
                 'schedule': {'0': ['8B'], '1': ['0.6B', '4B']}, 'workers': {}}
        processes, handles = {}, []

        def save():
            state['updated_unix'] = time.time()
            state['progress'] = {arm: read(out / 'arms' / arm / 'progress.json')
                                 for arm in ('0.6B', '4B', '8B')
                                 if (out / 'arms' / arm / 'progress.json').exists()}
            write_json(out / 'status.json', state)

        def launch(arm, gpu):
            log = (logs / (arm + '.log')).open('a')
            handles.append(log)
            cmd = [sys.executable, '-u', str(ROOT / 'scripts/experiments/run_reranker_capacity500.py'),
                   'worker', '--output', str(out), '--arm', arm, '--device', 'cuda:0']
            child = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                     stdout=log, stderr=subprocess.STDOUT)
            processes[arm] = child
            state['workers'][arm] = {'pid': child.pid, 'physical_gpu': gpu, 'started_unix': time.time()}
            print('started', arm, 'GPU', gpu, 'pid', child.pid, flush=True)
            save()

        try:
            launch('8B', 0)
            launch('0.6B', 1)
            while processes:
                for arm, child in list(processes.items()):
                    rc = child.poll()
                    if rc is None:
                        continue
                    state['workers'][arm].update(exit_code=rc, finished_unix=time.time())
                    del processes[arm]
                    if rc:
                        raise RuntimeError(f'{arm} worker failed with exit code {rc}; see logs/{arm}.log')
                    progress = read(out / 'arms' / arm / 'progress.json')
                    if progress['stage'] != 'completed' or progress['processed'] != 500:
                        raise RuntimeError(f'{arm} exited without all500 checkpoints')
                    print('completed', arm, flush=True)
                    if arm == '0.6B':
                        launch('4B', 1)
                save()
                if processes:
                    time.sleep(10)
            state['stage'] = 'auditing'
            save()
            analysis = ROOT / 'scripts/analysis/analyze_reranker_capacity500.py'
            with (logs / 'analysis.log').open('a') as log:
                subprocess.run([sys.executable, '-u', str(analysis), '--output', str(out)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            state['stage'] = 'completed'
            state['finished_unix'] = time.time()
            state['report'] = 'analysis/report.md'
            save()
            print('completed and audited', out / 'analysis/report.md', flush=True)
        except BaseException:
            state['stage'] = 'failed'
            state['error'] = traceback.format_exc()
            for child in processes.values():
                if child.poll() is None:
                    child.terminate()
            for child in processes.values():
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            save()
            raise
        finally:
            for log in handles:
                log.close()


if __name__ == '__main__':
    main()
