"""Compare all saved development checkpoints; never read the final test outcomes."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import read, save, verify
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def select(out, lock=False):
    protocol = verify(out)
    rows = read(out / 'data/validation.json')
    baseline = {name: sum(r['baseline_metrics'][key] if r['upstream_ok'] else 0. for r in rows) / len(rows)
                for name, key in [('MAP@10', 'average_precision_at_k'), ('Top1', 'top_1')]}
    candidates = []
    for trial in sorted((out / 'trials').iterdir()):
        if not (trial / 'protocol.json').exists():
            continue
        settings = read(trial / 'protocol.json')
        for path in sorted(trial.glob('validation_epoch*.json')):
            epoch = int(path.stem.removeprefix('validation_epoch'))
            result = read(path)
            if len(result['records']) != len(rows) or [r['id'] for r in result['records']] != [r['id'] for r in rows]:
                raise ValueError('Unpaired validation checkpoint')
            for weight, scores in result['summary'].items():
                dm, dt = scores['MAP@10'] - baseline['MAP@10'], scores['Top1'] - baseline['Top1']
                candidates.append({'trial': trial.name, 'arm': settings['arm'] if epoch else 'untrained_packet_control',
                    'epoch': epoch, 'weight': float(weight), 'input_tokens': settings['config']['input_tokens'],
                    'microbatch_tokens': settings['config']['microbatch_tokens'], 'metrics': scores,
                    'delta_MAP': dm, 'delta_Top1': dt, 'eligible': dm >= -1e-12 and dt >= -1e-12,
                    'joint_objective': .5 * (scores['MAP@10'] + scores['Top1']),
                    'validation_file': str(path.resolve()), 'validation_sha256': sha256_file(path),
                    'trial_protocol_sha256': sha256_file(trial / 'protocol.json'),
                    'adapter': str((trial / f'epoch{epoch}/adapter').resolve()) if epoch else None,
                    'validation_seconds': result['elapsed_seconds']})
    if not candidates:
        raise ValueError('No validation checkpoints yet')
    candidates.sort(key=lambda c: (-c['eligible'], -c['joint_objective'], -c['metrics']['MAP@10'],
                                   c['weight'], c['epoch'], c['trial']))
    result = {'scope': 'Development only; no final test metrics opened', 'validation_reports': len(rows),
              'baseline': baseline, 'best': candidates[0], 'candidates': candidates,
              'selection_rule': protocol['config']['selection'],
              'dataset_protocol_sha256': sha256_file(out / 'protocol.json'),
              'program_sha256': sha256_file(Path(__file__))}
    save(out / 'development_comparison.json', result)
    if lock:
        if (out / 'additional_trials_plan.json').exists():
            planned = read(out / 'additional_trials_plan.json')
            expected = planned['initial_trials'] + [r['name'] for r in planned['trials']]
            if any(not (out / 'trials' / name / 'summary.json').exists() for name in expected):
                raise ValueError('The preregistered additional trials are not all complete')
        running = [d.name for d in (out / 'trials').iterdir() if (d / 'protocol.json').exists()
                   and (not (d / 'status.json').exists() or read(d / 'status.json')['stage'] != 'completed')]
        if running:
            raise ValueError('Accuracy trials are still running: ' + str(running))
        target = out / 'accuracy_selection.json'
        if target.exists():
            raise FileExistsError('Accuracy selection already frozen')
        save(target, {**result, 'locked_at': datetime.now(timezone(timedelta(hours=8))).isoformat()})
    print(json.dumps({'baseline': baseline, 'best': candidates[0], 'evaluated_candidates': len(candidates)}, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--lock', action='store_true')
    args = parser.parse_args()
    select(args.output.resolve(), args.lock)
