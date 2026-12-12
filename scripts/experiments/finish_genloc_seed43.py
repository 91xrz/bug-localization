"""Adopt the active GenLoc seed43 worker, audit it, and finish without seed44."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts/experiments')]
from bug_localization.batch import write_json
from control_genloc_full_swe import aggregate_repetitions, completed_run, read, verified_run


def process_identity(pid):
    try:
        folder = Path('/proc') / str(pid)
        raw = (folder / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        return {'pid': pid, 'start_ticks': int(fields[19]), 'state': fields[0],
                'cmdline': (folder / 'cmdline').read_bytes().replace(b'\0', b' ').decode()}
    except FileNotFoundError:
        return None


def same_worker(current, expected):
    return (current is not None and current['state'] not in ('Z', 'X')
            and all(current.get(key) == expected.get(key) for key in ('pid', 'start_ticks', 'cmdline')))


def validated_request(root):
    request = read(root / 'STOP_AFTER_SEED43.json')
    if request['stop_after_seed'] != 43 or request['skip_seeds'] != [44]:
        raise ValueError('Expected the user instruction to finish seed43 and skip seed44')
    worker = request['active_worker']
    if ('scripts/retrieval/run_genloc.py' not in worker['cmdline']
            or str(root / 'configs/seed43.json') not in worker['cmdline']
            or str(root / 'seed43') not in worker['cmdline']):
        raise ValueError('Adopted worker does not match this seed43 run')
    return request


def finish(root):
    root = (PROJECT / root).resolve()
    request = validated_request(root)
    if (root / 'seed44').exists():
        raise ValueError('Unexpected seed44 artifacts; require inspection before finalization')
    with (root / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = request['active_worker']
        state = {'pid': os.getpid(), 'output': str(root), 'started_at': datetime.now(timezone.utc).isoformat(),
                 'status': 'running', 'stage': 'seed43', 'worker_pid': worker['pid'],
                 'adopted_existing_worker': True, 'last_verified_stage': 'seed42',
                 'stop_after_seed': 43, 'skip_seeds': [44], 'schedule_override': 'STOP_AFTER_SEED43.json'}

        def status(**values):
            state.update(values, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(root / 'controller_status.json', state)

        def progress():
            summary = read(root / 'seed43/summary.json')
            return {key: summary[key] for key in ('selected_samples', 'attempted_samples',
                    'successful_samples', 'failed_samples', 'pending_samples')}

        try:
            status(progress=progress())
            print('Continuing existing seed43 worker; seed44 is disabled.', flush=True)
            while same_worker(process_identity(worker['pid']), worker):
                status(progress=progress())
                time.sleep(10)
            # A dead worker is not proof of completion. Failures/pending work
            # must never be promoted to an audited final experiment.
            completed_run(root / 'seed43', 2294)
            with (root / 'seed43/.lock').open('a') as run_lock:
                fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                command = [str(PROJECT / '.venv/bin/python'), '-u', 'scripts/analysis/audit_genloc.py',
                           '--run', str(root / 'seed43')]
                status(stage='seed43_audit', worker_pid=None, progress=progress(), command=command)
                environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
                with (root / 'seed43_audit.log').open('a') as log:
                    audit = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                             stdout=log, stderr=subprocess.STDOUT,
                                             pass_fds=(lock.fileno(), run_lock.fileno()))
                    status(worker_pid=audit.pid)
                    while True:
                        try:
                            code = audit.wait(timeout=20)
                            break
                        except subprocess.TimeoutExpired:
                            status(progress=progress())
                if code:
                    raise RuntimeError(f'seed43 audit exited {code}; inspect seed43_audit.log')
                verified_run(root / 'seed43', 2294)
            if (root / 'seed44').exists():
                raise ValueError('seed44 unexpectedly appeared during finalization')
            result = aggregate_repetitions(root, [42, 43])
            result.update(original_planned_seeds=[42, 43, 44], skipped_seeds=[44],
                          scope='Two completed seeds; third repetition cancelled by user',
                          schedule_override='STOP_AFTER_SEED43.json')
            write_json(root / 'summary.json', result)
            status(status='completed', stage='completed', worker_pid=None,
                   last_verified_stage='seed43', completed_seeds=[42, 43], skipped_seeds=[44],
                   completion_reason='User requested stop after seed43; seed44 was not launched')
            print('seed42 and seed43 verified and summarized; stopped without seed44.', flush=True)
        except BaseException as error:
            status(status='stopped', error=str(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/genloc/20261209_full_swe'))
    finish(parser.parse_args().output)
