"""Run and audit GenLoc smoke6 followed by three frozen SWE2294 repetitions."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.batch import write_json
from bug_localization.embeddings import digest


def read(path):
    return json.loads(Path(path).read_text())


def completed_run(folder, expected_count):
    summary = read(folder / 'summary.json')
    if (summary['selected_samples'] != expected_count or summary['pending_samples']
            or summary['attempted_samples'] != expected_count
            or summary['status'] not in ('completed', 'completed_with_failures')
            or summary['metrics'] is None):
        raise ValueError(f'Incomplete GenLoc run: {folder}')
    return summary


def verified_run(folder, expected_count):
    summary = completed_run(folder, expected_count)
    verified = read(folder / 'verification.json')
    if (verified['status'] != 'passed' or not verified['complete']
            or verified['samples'] != expected_count or verified['pending']
            or verified['identity_sha256'] != summary['identity_sha256']
            or verified['metrics'] != summary['metrics']):
        raise ValueError(f'Incomplete or mismatched GenLoc audit: {folder}')
    return summary, verified


def aggregate_repetitions(root, seeds, expected_count=2294):
    repetitions = []
    common_identity = None
    for seed in seeds:
        folder = root / f'seed{seed}'
        summary, verified = verified_run(folder, expected_count)
        config = read(folder / 'effective_config.json')['genloc']
        if config['seed'] != seed:
            raise ValueError('Repetition seed differs from the frozen plan')
        run_provenance = read(folder / 'provenance.json')
        identity = run_provenance['identity']
        identity['config'].pop('seed', None)
        identity['generation']['settings'].pop('seed', None)
        if common_identity is None:
            common_identity = identity
        elif identity != common_identity:
            raise ValueError('Repeated runs used different model, implementation, or protocol identities')
        repetitions.append({'seed': seed, 'run': str(folder),
                            'successful': summary['successful_samples'],
                            'failed': summary['failed_samples'], 'metrics': summary['metrics'],
                            'initial_retrieval_metrics': summary['initial_retrieval_metrics'],
                            'usage': verified['usage'],
                            'selection_sha256': verified['selection_sha256'],
                            'identity_sha256': verified['identity_sha256'],
                            'implementation_amendments': run_provenance.get('implementation_amendments', [])})
    if len({r['selection_sha256'] for r in repetitions}) != 1:
        raise ValueError('Repeated runs used different selections')
    result = {'status': 'completed', 'is_final': True, 'seeds': seeds,
              'samples_per_seed': expected_count, 'repetitions': repetitions,
              'aggregation': 'Mean and sample standard deviation (ddof=1) of separately scored runs; failures zero; no union of hits',
              'metrics': {}, 'initial_retrieval_metrics': {}}
    for group in ('metrics', 'initial_retrieval_metrics'):
        for metric in repetitions[0][group]:
            values = [r[group][metric] for r in repetitions]
            result[group][metric] = {'mean': statistics.mean(values),
                                     'std': statistics.stdev(values)}
    return result


def control(output, config_path):
    root = (PROJECT / output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'STOP_AFTER_SEED43.json').exists():
        sys.path.insert(0, str(PROJECT / 'scripts/experiments'))
        from finish_genloc_seed43 import finish
        return finish(root)
    lock = (root / '.controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(PROJECT / config_path)
    seeds = config['repeat_seeds']
    if seeds != [42, 43, 44] or config['max_samples'] != 2294:
        raise ValueError('This experiment freezes all 2294 reports and seeds 42/43/44')
    selection = read(PROJECT / config['selection_manifest'])
    if len(selection['samples']) != 2294:
        raise ValueError('Full selection does not contain 2294 reports')
    plan = {'config': config, 'selection_sha256': selection['selection_sha256'],
            'stages': ['smoke6', 'seed42', 'seed43', 'seed44'],
            'smoke_gate': 'Complete independent audit, at least one successful localization and actual tool execution; recorded sample failures allowed',
            'failure_policy': 'Model failures count zero in each full denominator; infrastructure errors stop with pending samples'}
    plan_path = root / 'run_plan.json'
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError('Frozen run plan differs; use a new output directory')
    write_json(plan_path, plan)
    (root / 'configs').mkdir(exist_ok=True)
    python = str(PROJECT / '.venv/bin/python')
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    state = {'pid': os.getpid(), 'output': str(root), 'configuration': str(config_path),
             'plan_sha256': digest(plan), 'started_at': datetime.now(timezone.utc).isoformat()}

    def status(**fields):
        state.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'controller_status.json', state)

    def stage(name, command, run_folder, *, allow_completed_failures=False):
        status(status='running', stage=name, command=command, worker_pid=None)
        print('GenLoc stage:', name, flush=True)
        with (root / f'{name}.log').open('a') as log:
            process = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            status(worker_pid=process.pid)
            while True:
                try:
                    code = process.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    progress = run_folder / 'summary.json'
                    status(progress={k: v for k, v in read(progress).items()
                                     if k in ('selected_samples', 'attempted_samples',
                                              'successful_samples', 'failed_samples', 'pending_samples')}
                           if progress.exists() else {})
        if code:
            if code != 3 or not allow_completed_failures:
                raise RuntimeError(f'{name} exited {code}; inspect {root / (name + ".log")}')
            completed_run(run_folder, 6 if name == 'smoke6' else 2294)

    try:
        manifest_path = PROJECT / config['server_manifest']
        gpu = read(manifest_path.parent / 'gpu_verification.json')
        server = read(manifest_path)
        if (gpu['status'] != 'verified' or gpu['model_sha256'] != server['gguf_sha256']
                or gpu['server_sha256'] != server['server_sha256']):
            raise ValueError('GenLoc GPU server has not been verified')
        for name, seed, smoke in [('smoke6', 42, True)] + [(f'seed{s}', s, False) for s in seeds]:
            run_folder = root / name
            settings = dict(config, seed=seed)
            if smoke:
                settings.update(selection_manifest=config['smoke_selection_manifest'], max_samples=6,
                                purpose='GenLoc full2294 three-seed protocol: operational smoke6',
                                stop_after_failures=0)
            frozen_config = root / 'configs' / f'{name}.json'
            if frozen_config.exists() and read(frozen_config) != settings:
                raise ValueError('Frozen stage configuration differs')
            write_json(frozen_config, settings)
            # Runner verifies its immutable implementation/model/config identity on resume.
            stage(name, [python, '-u', 'scripts/retrieval/run_genloc.py', '--config', str(frozen_config),
                         '--output', str(run_folder)], run_folder, allow_completed_failures=True)
            completed_run(run_folder, 6 if smoke else 2294)
            stage(name + '_audit', [python, '-u', 'scripts/analysis/audit_genloc.py',
                                   '--run', str(run_folder)], run_folder)
            summary, verified = verified_run(run_folder, 6 if smoke else 2294)
            if smoke and (summary['successful_samples'] < 1 or verified['checks'].get('tool_calls', 0) < 1):
                raise ValueError('Smoke did not demonstrate successful native-tool localization')
            status(last_verified_stage=name)
        write_json(root / 'summary.json', aggregate_repetitions(root, seeds))
        status(status='completed', stage='completed', worker_pid=None)
    except BaseException as error:
        status(status='stopped', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/genloc/20261209_full_swe'))
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/genloc_full_swe_20261209.json'))
    arguments = parser.parse_args()
    control(arguments.output, arguments.config)
