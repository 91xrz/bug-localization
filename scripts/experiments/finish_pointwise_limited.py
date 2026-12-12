"""Finish the matched30-teacher experiment and independently verify its results."""
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import read, save, now
from bug_localization.snapshot import sha256_file

out = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'


def finish():
    save(out / 'status.json', {'stage': 'waiting_for_joint_teacher_limited', 'updated_at': now()})
    end = time.monotonic() + 7200
    path = out / 'trials/joint_teacher_limited/status.json'
    while time.monotonic() < end:
        state = read(path)
        if state['stage'] == 'completed':
            break
        if state['stage'] == 'error':
            raise RuntimeError('Matched joint teacher student failed')
        time.sleep(5)
    else:
        raise TimeoutError('Matched joint student exceeded two hours')
    save(out / 'status.json', {'stage': 'training_pointwise_teacher_limited', 'updated_at': now()})
    command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/experiments/train_pointwise_limited.py'),
               '--action', 'train', '--arm', 'pointwise_teacher_limited', '--device', 'cuda:0',
               '--output', str(out)]
    with (out / 'pointwise_teacher_limited.log').open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    save(out / 'status.json', {'stage': 'verifying_limited_pilot', 'updated_at': now()})
    subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/analysis/analyze_pointwise_limited.py'),
                    '--output', str(out)], cwd=ROOT, check=True)
    report = read(out / 'limited_report.json')
    save(out / 'status.json', {'stage': 'completed', 'variant': 'matched30_teacher_50_gold',
        'updated_at': now(), 'report': 'limited_report.md',
        'report_sha256': sha256_file(out / 'limited_report.json'),
        'screening_passed': report['engineering_gate']['passed']})
    print('Completed and verified:', out / 'limited_report.md', flush=True)


if __name__ == '__main__':
    try:
        finish()
    except Exception as error:
        save(out / 'status.json', {'stage': 'limited_pilot_error', 'error': str(error), 'updated_at': now()})
        raise
