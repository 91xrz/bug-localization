"""Complete the bounded pilot after the independent gold and teacher jobs start."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import read, save, now
from run_4b_distillation import verify
from bug_localization.snapshot import sha256_file


def wait_gold(out):
    end = time.monotonic() + 7200
    while time.monotonic() < end:
        state = read(out / 'trials/gold_control/status.json')
        if state['stage'] == 'completed':
            return
        if state['stage'] == 'error':
            raise RuntimeError('Gold control failed; inspect gold_control.log')
        time.sleep(5)
    raise TimeoutError('Gold control exceeded two hours')


def export_teacher(out):
    training_ids = {r['id'] for r in read(out / 'data/train.json')}
    end = time.monotonic() + 7200
    while time.monotonic() < end:
        result = read(out / 'teacher_results.json')
        if training_ids <= {r['id'] for r in result['records']}:
            break
        if result['failures'] or result['budget_exhausted']:
            raise RuntimeError('Teacher collection failed or exhausted its fixed budget')
        time.sleep(5)
    else:
        raise TimeoutError('Teacher collection exceeded two hours')
    expected = [r for r in read(out / 'data/teacher_inputs.json') if r['split'] == 'train']
    records = [r for r in result['records'] if r['split'] == 'train']
    by_id = {r['id']: r for r in records}
    if set(by_id) != {r['id'] for r in expected} or len(by_id) != len(records):
        raise ValueError('Teacher report inventory changed')
    scores = {}
    for row in expected:
        record = by_id[row['id']]
        head = [f['path'] for f in sorted(row['files'], key=lambda f: f['index'])]
        if record['head'] != head or record['split'] != row['split'] or len(record['scores']) != 10:
            raise ValueError('Teacher file alignment changed')
        if not all(type(s) is int and 0 <= s <= 100 for s in record['scores']):
            raise ValueError('Invalid teacher score')
        if row['split'] == 'train':
            scores[row['id']] = record['scores']
    if set(scores) != {r['id'] for r in read(out / 'data/train.json')}:
        raise ValueError('Teacher scores do not cover the training sample')
    dest = out / 'data/pointwise_scores.json'
    save(dest, scores)
    snapshot = out / 'teacher_training_snapshot.json'
    save(snapshot, {'records': records, 'created_at': now(),
         'source_progress': {'scored_files': result['scored_files'], 'attempts': result['attempts']}})
    save(out / 'teacher_data_manifest.json', {'created_at': now(), 'scores_sha256': sha256_file(dest),
        'protocol_sha256': sha256_file(out / 'protocol.json'),
        'teacher_training_snapshot_sha256': sha256_file(snapshot),
        'teacher_manifest_sha256': sha256_file(out / 'teacher_manifest.json'),
        'teacher_scheduler_amendment_sha256': sha256_file(out / 'teacher_scheduler_amendment.json'),
        'train_reports': len(scores), 'development_scores_enter_training': False})


def run_arm(out, arm, device):
    path = out / 'trials' / arm / 'status.json'
    if path.exists():
        if read(path)['stage'] == 'completed':
            return
        raise FileExistsError('Trial already started: ' + arm)
    save(out / 'status.json', {'stage': arm, 'updated_at': now()})
    command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/experiments/train_pointwise_pilot.py'),
               '--action', 'train', '--arm', arm, '--device', device, '--output', str(out)]
    with (out / (arm + '.log')).open('x') as log:
        print('Starting', arm, now(), flush=True)
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def finish(out, device):
    verify(out)
    save(out / 'status.json', {'stage': 'waiting_for_gold_control', 'updated_at': now()})
    wait_gold(out)
    run_arm(out, 'joint_teacher', device)
    save(out / 'status.json', {'stage': 'waiting_for_teacher_scores', 'updated_at': now()})
    export_teacher(out)
    run_arm(out, 'pointwise_teacher', device)
    save(out / 'status.json', {'stage': 'ready_for_analysis', 'updated_at': now()})
    print('All three matched students completed.', flush=True)


def report_when_ready(out):
    end = time.monotonic() + 14400
    while time.monotonic() < end:
        teacher = read(out / 'teacher_results.json')
        states = [out / 'trials' / arm / 'status.json'
                  for arm in ('gold_control', 'joint_teacher', 'pointwise_teacher')]
        if teacher['complete'] and all(p.exists() and read(p)['stage'] == 'completed' for p in states):
            break
        if teacher['failures'] or teacher['budget_exhausted']:
            raise RuntimeError('Teacher failed; cannot finalize the pilot')
        if any(p.exists() and read(p)['stage'] == 'error' for p in states):
            raise RuntimeError('Student training failed; cannot finalize the pilot')
        time.sleep(10)
    else:
        raise TimeoutError('Pilot did not finish within four hours')
    command = [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/analysis/analyze_pointwise_pilot.py'),
               '--output', str(out)]
    subprocess.run(command, cwd=ROOT, check=True)
    report = read(out / 'final_report.json')
    save(out / 'status.json', {'stage': 'completed', 'updated_at': now(),
        'screening_passed': report['engineering_gate']['passed'],
        'report_sha256': sha256_file(out / 'final_report.json')})
    print('Verified report completed:', out / 'report.md', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--report-when-ready', action='store_true')
    args = p.parse_args()
    try:
        if args.report_when_ready:
            report_when_ready(args.output.resolve())
        else:
            finish(args.output.resolve(), args.device)
    except Exception as error:
        save(args.output / 'status.json', {'stage': 'error', 'error': str(error), 'updated_at': now()})
        raise
