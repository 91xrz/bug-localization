"""Own and resume B-generator comparison with the frozen distilled C baseline."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.snapshot import sha256_file

PYTHON = str(ROOT / '.venv/bin/python')
GENERATOR = 'scripts/experiments/run_b_generator_generate.py'
DOWNSTREAM = 'scripts/experiments/run_b_generator_retrieval.py'
EVALUATOR = 'scripts/analysis/evaluate_b_generator_swap.py'
DISTILLED = 'scripts/experiments/run_b_generator_distilled.py'
DISTILLED_EVALUATOR = 'scripts/analysis/evaluate_b_generator_distilled.py'
RETRIEVAL_EVALUATOR = 'scripts/analysis/evaluate_b_generator_retrieval.py'
DISTILLED_CONFIG = ROOT / 'configs/experiments/b_generator_swap_distilled_20261204.json'


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def stop(process):
    if process and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=30)


def freeze(folder, filename, value):
    path = folder / filename
    if path.exists() and read(path) != value:
        raise ValueError('Frozen controller input changed: ' + str(path))
    write_json(path, value)


def require_smoke(smoke, hashes, arms, seeds):
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    require(smoke.get('status') == 'completed', 'A completed smoke is required')
    require(smoke.get('files_sha256') == hashes, 'Implementation changed since the smoke')
    for arm in arms:
        for seed in seeds:
            result = smoke.get('validated_arms', {}).get(arm, {}).get(str(seed), {})
            require(result.get('attempted_samples') == 3 and result.get('pending_samples') == 0,
                    'Smoke must finish all three fixed samples for both seeds')
            require(result.get('successful_samples', 0) >= 1,
                    'Smoke requires a valid end-to-end result per model and seed')


def run(args):
    config_path = args.config.resolve()
    config = read(config_path)
    distilled_config = read(DISTILLED_CONFIG)
    root = ROOT / config['output']
    folder = root / args.phase
    folder.mkdir(exist_ok=True)
    arms = list(config['arms'])
    positions = read(root / 'smoke_selection.json')['positions'] if args.phase == 'smoke' else None
    expected = 3 if positions else 2294
    if len(read(root / 'selection.json')['samples']) != 2294:
        raise ValueError('Full SWE2294 selection required')
    files = [Path(__file__), config_path, ROOT / GENERATOR, ROOT / DOWNSTREAM, ROOT / EVALUATOR,
             DISTILLED_CONFIG, ROOT / DISTILLED, ROOT / DISTILLED_EVALUATOR, ROOT / RETRIEVAL_EVALUATOR,
             ROOT / distilled_config['baseline_definition'], ROOT / distilled_config['bundle'] / 'manifest.json',
             ROOT / distilled_config['bundle'] / 'inference.json',
             root / 'selection.json', root / 'smoke_selection.json', root / 'experiment_plan.json', root / 'primary_protocol.json',
             ROOT / 'src/bug_localization/b_generator_swap.py']
    # Record shared scientific dependencies too, keeping historical files untouched.
    files += [ROOT / 'src/bug_localization' / (name + '.py') for name in (
        'report_hypothesis', 'embeddings', 'reranking', 'lightweight_hypothesis', 'evidence_packets',
        'bm25', 'batch', 'vector', 'aggregation', 'snapshot', 'model_files', 'bounded_c')]
    files += [ROOT / 'scripts/experiments' / (name + '.py') for name in (
        'run_direct_hypothesis', 'run_recall_full', 'run_recall_paired',
        'run_ab_structure_c500', 'run_bounded_c_full_swe', 'run_frozen_distilled_baseline',
        'evaluate_joint_margin_distillation')]
    files += [ROOT / 'scripts/analysis' / (name + '.py') for name in (
        'analyze_max_margin_full',)]
    hashes = {str(p): sha256_file(p) for p in files}
    with (root / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(folder, 'protocol.json', {'phase': args.phase, 'files_sha256': hashes, 'positions': positions,
                                       'groups': ['parallel_generation', 'serial_retrieval', 'raw_diagnostic_smoke_only',
                                                  'reference_identity', 'paired_distilled_seeds', 'distilled_evaluation']})
        state = {'status': 'starting', 'phase': args.phase, 'pid': os.getpid(), 'started_at': now(),
                 'files_sha256': hashes, 'expected_per_arm': expected, 'processes': {}}
        def status(**values):
            state.update(values, updated_at=now())
            write_json(folder / 'status.json', state)
        def check_inputs():
            for path, checksum in hashes.items():
                if sha256_file(Path(path)) != checksum:
                    raise ValueError('Frozen input changed: ' + path)
        def wait_memory(gpus, minimum):
            while True:
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                               '--format=csv,noheader,nounits'], text=True)
                free = {int(a): int(b) for a, b in (line.split(',') for line in raw.splitlines())}
                if all(free.get(gpu, 0) >= minimum for gpu in gpus):
                    return
                status(status='waiting_for_gpu', free_mib=free, minimum_free_mib=minimum)
                time.sleep(15)
        common = ['--config', str(config_path), '--output', str(root)]
        subset = ['--positions', ','.join(map(str, positions))] if positions else []
        def group(stage, names, script, extras, minimum, alternate_config=None, progress_relative=None):
            check_inputs()
            processes, logs = {}, []
            try:
                wait_memory([config['arms'][arm]['physical_gpu'] for arm in names], minimum)
                status(status='running', stage=stage)
                for arm in names:
                    log = (folder / (stage + '_' + arm + '.log')).open('a')
                    logs.append(log)
                    options = common if alternate_config is None else ['--config', str(alternate_config), '--output', str(root)]
                    argv = [PYTHON, '-u', script, *options, '--model', arm, *extras, *subset]
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(config['arms'][arm]['physical_gpu']),
                           'OMP_NUM_THREADS': str(config['cpu_threads']), 'MKL_NUM_THREADS': str(config['cpu_threads']),
                           'OPENBLAS_NUM_THREADS': str(config['cpu_threads']), 'TOKENIZERS_PARALLELISM': 'false',
                           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
                    processes[arm] = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    state['processes'][stage + ':' + arm] = {'pid': processes[arm].pid, 'argv': argv, 'status': 'running'}
                status()
                pending = set(names)
                while pending:
                    for arm in list(pending):
                        process = processes[arm]
                        progress_path = root / arm / (progress_relative or {'generation': 'generation_status.json',
                            'retrieval': 'retrieval/summary.json', 'score': 'score/summary.json'}[stage])
                        if progress_path.exists():
                            progress = read(progress_path)
                            if progress.get('selected_samples') == expected:
                                state['processes'][stage + ':' + arm]['progress'] = {key: progress[key]
                                    for key in ('processed', 'successful', 'failed', 'pending',
                                                'attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')
                                    if key in progress}
                        if process.poll() is not None:
                            if process.returncode != 0:
                                raise RuntimeError(f'{stage}/{arm} stopped with exit {process.returncode}; see its log')
                            state['processes'][stage + ':' + arm]['status'] = 'completed'
                            pending.remove(arm)
                    status()
                    if pending:
                        time.sleep(15)
                check_inputs()
            finally:
                for process in processes.values():
                    stop(process)
                for log in logs:
                    log.close()
        status()
        try:
            if args.phase == 'full':
                require_smoke(read(root / 'smoke/status.json'), hashes, arms, distilled_config['seeds'])
            group('generation', arms, GENERATOR, [], config['generation_min_free_mib'])
            for arm in arms:
                group('retrieval', [arm], DOWNSTREAM, ['--stage', 'retrieve'], config['retrieval_min_free_mib'])
            if args.phase == 'smoke':
                group('score', arms, DOWNSTREAM, ['--stage', 'score'], config['score_min_free_mib'])
            status(stage='evaluation')
            with (folder / 'evaluation.log').open('a') as log:
                subprocess.run([PYTHON, '-u', EVALUATOR, '--config', str(config_path), '--prepare-reference', *subset],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                if args.phase == 'smoke':
                    subprocess.run([PYTHON, '-u', EVALUATOR, '--config', str(config_path), '--evaluate', *subset],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                    audit = read(root / 'evaluation_smoke/comparison.json')
                    if audit['status'] != 'completed':
                        raise ValueError('Original-score diagnostic smoke is incomplete')
            for seed in distilled_config['seeds']:
                group(f'distilled_seed{seed}', arms, DISTILLED, ['--seed', str(seed)],
                      distilled_config['minimum_free_mib'], alternate_config=DISTILLED_CONFIG,
                      progress_relative=f'distilled/seed{seed}/summary.json')
            status(stage='distilled_evaluation')
            with (folder / 'evaluation_distilled.log').open('a') as log:
                for action in ('--prepare-reference', '--evaluate'):
                    subprocess.run([PYTHON, '-u', DISTILLED_EVALUATOR, '--config', str(DISTILLED_CONFIG), action, *subset],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run([PYTHON, '-u', RETRIEVAL_EVALUATOR, '--config', str(DISTILLED_CONFIG), '--evaluate', *subset],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            primary_path = root / ('evaluation_distilled_smoke' if positions else 'evaluation_distilled') / 'comparison.json'
            primary = read(primary_path)
            if primary['status'] != 'completed' or primary['is_final'] != (args.phase == 'full'):
                raise ValueError('Primary distilled evaluation is incomplete')
            if (primary['selected_samples'] != expected
                    or primary['selection_sha256'] != read(root / 'selection.json')['selection_sha256']
                    or primary['bundle_manifest_sha256'] != distilled_config['manifest_sha256']
                    or primary['primary_partition'] != 'test1294'
                    or primary['primary_variant'] != 'full_distilled'
                    or primary['seeds'] != distilled_config['seeds']):
                raise ValueError('Primary distilled evaluation identity or scope differs')
            retrieval_path = root / ('evaluation_retrieval_smoke' if positions else 'evaluation_retrieval') / 'comparison.json'
            retrieval = read(retrieval_path)
            if (retrieval['status'] != 'completed' or retrieval['is_final'] != (args.phase == 'full')
                    or retrieval['selected_samples'] != expected or retrieval['stages'] != ['B', 'AB']
                    or retrieval['selection_sha256'] != primary['selection_sha256']
                    or retrieval['primary_partition'] != 'test1294'):
                raise ValueError('B/AB retrieval evaluation is incomplete or changed scope')
            validated = {}
            for arm in arms:
                validated[arm] = {}
                for seed in distilled_config['seeds']:
                    result = read(root / arm / f'distilled/seed{seed}/summary.json')
                    if (result['attempted_samples'] != expected or result['pending_samples'] != 0
                            or result['successful_samples'] + result['failed_samples'] != expected):
                        raise ValueError('Incomplete terminal distilled results: ' + arm)
                    validated[arm][str(seed)] = {k: result[k] for k in ('attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')}
            check_inputs()
            status(status='completed', stage='completed', validated_arms=validated, finished_at=now(),
                   primary_evaluation_file=str(primary_path), primary_evaluation_sha256=sha256_file(primary_path),
                   retrieval_evaluation_file=str(retrieval_path), retrieval_evaluation_sha256=sha256_file(retrieval_path))
        except BaseException as error:
            status(status='stopped', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_20261204.json')
    parser.add_argument('--phase', choices=('smoke', 'full'), required=True)
    def interrupted(signum, frame):
        raise InterruptedError('Controller interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    run(parser.parse_args())
