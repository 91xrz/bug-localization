"""Run the fixed smoke gate and then the authorized full B substitution study."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/b_generator_swap/20261204_v1'


def state(**values):
    values.update(pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat())
    path = OUTPUT / 'queue_status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2) + '\n')
    temporary.replace(path)


if __name__ == '__main__':
    with (OUTPUT / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for phase in ('smoke', 'full'):
            state(status='running', phase=phase)
            with (OUTPUT / f'{phase}_controller.log').open('a') as log:
                result = subprocess.run([sys.executable, '-u', 'scripts/experiments/control_b_generator_swap.py',
                                         '--phase', phase], cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                state(status='stopped', phase=phase, exit_code=result.returncode,
                      detail='See phase status and controller log; the next phase was not started.')
                raise SystemExit(result.returncode)
        state(status='completed', phase='completed')
