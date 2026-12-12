"""Bootstrap the raw downstream smoke while the primary evaluation is prepared."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json

if __name__ == '__main__':
    config_path = ROOT / 'configs/experiments/b_generator_swap_20261204.json'
    config = json.loads(config_path.read_text())
    root = ROOT / config['output']
    folder = root / 'smoke'
    positions = ','.join(map(str, json.loads((root / 'smoke_selection.json').read_text())['positions']))
    children, logs = [], []
    try:
        for stage in ('retrieve', 'score'):
            write_json(folder / 'raw_bootstrap_status.json', {'status': 'running', 'stage': stage, 'pid': os.getpid()})
            for arm, settings in config['arms'].items():
                log = (folder / f'{stage}_{arm}.log').open('a'); logs.append(log)
                p = subprocess.Popen([str(ROOT / '.venv/bin/python'), '-u',
                    'scripts/experiments/run_b_generator_retrieval.py', '--config', str(config_path),
                    '--output', str(root), '--stage', stage, '--model', arm, '--positions', positions],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(settings['physical_gpu']),
                         'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'})
                children.append(p)
                if stage == 'retrieve' and p.wait() != 0:
                    raise RuntimeError('Retrieval smoke failed: ' + arm)
            if any(p.wait() != 0 for p in children):
                raise RuntimeError('Scoring smoke failed')
        write_json(folder / 'raw_bootstrap_status.json', {'status': 'completed'})
    except BaseException as error:
        write_json(folder / 'raw_bootstrap_status.json', {'status': 'stopped', 'error': str(error)})
        for child in children:
            if child.poll() is None:
                child.terminate()
        raise
    finally:
        for log in logs:
            log.close()
