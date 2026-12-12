"""Complete all2294 evaluation for the already selected Max students; never train."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.snapshot import sha256_file
from train_max_margin_distillation import DEFAULT, read, verify, load_model
from train_c_lora import load_adapter
from evaluate_max_margin_distillation import (save, digest, evaluate, student_fingerprint,
                                              validate_test_selection)

EXTENSION = 'full_evaluation_20261204'
SPLIT_COUNTS = {'train': 600, 'validation': 400, 'test': 1294}


def source_models(selection):
    """Use both locked seeds, without selecting another epoch or a best seed."""
    selected = selection['best_student']
    models = {'base': {'seed': None, 'adapter_path': None, 'adapter_sha256': None,
                       'labels': {'train': 'full_base_train', 'validation': 'base_validation',
                                  'test': 'base_test'}}}
    for model in selection['models']:
        key = f"seed{model['seed']}"
        if model['seed'] is None or key in models:
            raise ValueError('Expected distinct selected student seeds')
        models[key] = {**model, 'labels': {'train': f'full_{key}_train',
                      'validation': f"{model['trial']}_epoch{selected['epoch']}",
                      'test': f'test_{key}'}}
    if len(models) != 3:
        raise ValueError('This full evaluation requires both locked student seeds')
    return models


def validate_source_pair(manifests, counts):
    """Validation and test reuse requires the identical actual model and scorer."""
    if counts != {'validation': 400, 'test': 1294}:
        raise ValueError('Incomplete reusable evaluation splits')
    fields = ('student_sha256', 'config_sha256', 'evaluator_sha256', 'scorer_sha256',
              'formula', 'head', 'chunk_max_tokens', 'joint_max_tokens')
    for key in fields:
        if manifests['validation'][key] != manifests['test'][key]:
            raise ValueError('Reusable evaluation identity differs: ' + key)
    if (manifests['test']['formula'] != '.75z+.25u+4p' or manifests['test']['head'] != 10
            or manifests['test']['chunk_max_tokens'] != 1536
            or manifests['test']['joint_max_tokens'] != 4096):
        raise ValueError('Reusable scores use another evaluation rule')
    return manifests['test']['student_sha256']


def prepare(out, extension):
    original = verify(out)
    if read(out / 'status.json')['stage'] != 'completed':
        raise ValueError('Finish the original experiment before the descriptive full replay')
    selection = read(out / 'selection_locked.json')
    if selection['protocol_sha256'] != sha256_file(out / 'protocol.json'):
        raise ValueError('Selection is not from this experiment')
    models = source_models(selection)
    rows = {s: read(out / 'data' / (s + '.json')) for s in SPLIT_COUNTS}
    flat = [r for group in rows.values() for r in group]
    if ({s: len(rs) for s, rs in rows.items()} != SPLIT_COUNTS
            or len({r['id'] for r in flat}) != 2294 or len({r['position'] for r in flat}) != 2294
            or {r['position'] for r in flat} != set(range(1, 2295))):
        raise ValueError('Split union does not contain exactly2294 distinct original reports')
    files = [Path(__file__), ROOT / 'scripts/analysis/analyze_max_margin_full.py',
             out / 'protocol.json', out / 'selection_locked.json',
             *[out / 'data' / (s + '.json') for s in SPLIT_COUNTS]]
    all_configs = set()
    for key, model in models.items():
        if model['adapter_path']:
            validate_test_selection(out, model['adapter_path'])
            files += [Path(model['adapter_path']) / 'adapter.safetensors',
                      Path(model['adapter_path']) / 'adapter_config.json']
        manifests, counts = {}, {}
        for split in ('validation', 'test'):
            folder = out / 'evaluations' / model['labels'][split]
            manifest = read(folder / 'manifest.json')
            summary = read(folder / 'summary.json')
            manifests[split], counts[split] = manifest, summary['reports']
            if manifest['rows_sha256'] != digest(rows[split]):
                raise ValueError('Reusable results contain another split')
            if summary['manifest_sha256'] != digest(manifest):
                raise ValueError('Reusable summary has another manifest')
            if summary['student_sha256'] != manifest['student_sha256']:
                raise ValueError('Reusable summary has another model')
            if manifest['evaluator_sha256'] != sha256_file(ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py'):
                raise ValueError('Scoring implementation changed')
            if manifest['scorer_sha256'] != sha256_file(ROOT / 'src/bug_localization/reranking.py'):
                raise ValueError('Production chunk scorer changed')
            if len(list((folder / 'cases').glob('*.json'))) != SPLIT_COUNTS[split]:
                raise ValueError('Missing reusable evaluation cases')
            all_configs.add(manifest['config_sha256'])
            files += [folder / 'manifest.json', folder / 'summary.json']
        model['student_sha256'] = validate_source_pair(manifests, counts)
    if len(all_configs) != 1:
        raise ValueError('Models used different evaluation configurations')
    extension.mkdir(parents=True, exist_ok=True)
    protocol = {'original_output': str(out), 'source_protocol_sha256': sha256_file(out / 'protocol.json'),
                'selection_sha256': sha256_file(out / 'selection_locked.json'), 'models': models,
                'files_sha256': {str(p.resolve()): sha256_file(p) for p in files},
                'counts': {'all': 2294, **SPLIT_COUNTS}, 'config': original['config'],
                'reused_model_reports': 3 * (400 + 1294), 'fresh_model_reports': 3 * 600,
                'scope': 'Descriptive all2294 replay of the fixed selected models. Reuse development400 and test1294; '
                         'score only training600. Report every split separately, full includes training exposure, '
                         'validation was used for selection, and the original historical1294 test result remains unchanged. '
                         'No training, hyperparameter change, model selection or ensembling.'}
    target = extension / 'protocol.json'
    if target.exists() and read(target) != protocol:
        raise ValueError('Extension protocol is already frozen with different contents')
    save(target, protocol)
    return protocol


def verify_extension(out, extension):
    verify(out)
    protocol = read(extension / 'protocol.json')
    if Path(protocol['original_output']).resolve() != out.resolve():
        raise ValueError('Extension belongs to another original experiment')
    for filename, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(filename)) != checksum:
            raise ValueError('Full-evaluation dependency changed: ' + filename)
    return protocol


def worker(out, extension, model_key, device):
    protocol = verify_extension(out, extension)
    if model_key not in protocol['models']:
        raise ValueError('Unknown selected model')
    spec = protocol['models'][model_key]
    rr = load_model(out, device)
    if spec['adapter_path']:
        validate_test_selection(out, spec['adapter_path'])
        load_adapter(rr, spec['adapter_path'])
    if student_fingerprint(rr) != spec['student_sha256']:
        raise ValueError('Loaded model differs from the reused development/test model')
    rows = read(out / 'data/train.json')
    summary = evaluate(rr, rows, out, spec['labels']['train'], device, protocol['config'])
    if summary['reports'] != 600 or summary['student_sha256'] != spec['student_sha256']:
        raise ValueError('Incomplete or different-model training-cohort evaluation')
    print(model_key, summary['methods'], flush=True)


def control(out, extension):
    protocol = verify_extension(out, extension)
    extension.mkdir(parents=True, exist_ok=True)
    logs = extension / 'logs'
    logs.mkdir(exist_ok=True)
    with (extension / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'stage': 'scoring_missing_training_reports', 'pid': os.getpid(),
                 'started_unix': time.time(), 'fresh_model_reports': 1800,
                 'reused_model_reports': 5082, 'workers': {}}
        state_path = extension / 'status.json'
        if state_path.exists():
            previous = read(state_path)
            state['started_unix'] = previous['started_unix']
            state['resumed_unix'] = time.time()
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        students = [key for key in protocol['models'] if key != 'base']
        queues = {0: ['base', students[0]], 1: [students[1]]}
        active, handles = {}, []

        def persist():
            state['updated_unix'] = time.time()
            state['progress'] = {}
            for key, spec in protocol['models'].items():
                folder = out / 'evaluations' / spec['labels']['train']
                if (folder / 'summary.json').exists():
                    state['progress'][key] = {'stage': 'completed', 'reports': read(folder / 'summary.json')['reports']}
                elif (folder / 'progress.json').exists():
                    state['progress'][key] = {'stage': 'running', **read(folder / 'progress.json')}
            save(state_path, state)

        def launch(gpu, model_key):
            log = (logs / f'{model_key}.log').open('a')
            handles.append(log)
            cmd = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--output', str(out),
                   '--extension', str(extension), '--model', model_key, '--device', 'cuda:0']
            child = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                     stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = (model_key, child)
            state['workers'][model_key] = {'pid': child.pid, 'physical_gpu': gpu, 'started_unix': time.time()}
            print('started', model_key, 'gpu', gpu, 'pid', child.pid, flush=True)
            persist()

        try:
            for gpu in queues:
                launch(gpu, queues[gpu].pop(0))
            while active:
                for gpu, (model_key, child) in list(active.items()):
                    rc = child.poll()
                    if rc is None:
                        continue
                    state['workers'][model_key].update(exit_code=rc, finished_unix=time.time())
                    del active[gpu]
                    if rc:
                        raise RuntimeError(f'{model_key} failed with exit{rc}; see logs/{model_key}.log')
                    print('completed', model_key, flush=True)
                    if queues[gpu]:
                        launch(gpu, queues[gpu].pop(0))
                persist()
                if active:
                    time.sleep(10)
            state['stage'] = 'aggregating_and_auditing'
            persist()
            command = [sys.executable, '-u', str(ROOT / 'scripts/analysis/analyze_max_margin_full.py'),
                       '--output', str(out), '--extension', str(extension)]
            with (logs / 'analysis.log').open('a') as handle:
                subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            if read(extension / 'analysis/summary.json')['status'] not in ('passed', 'completed'):
                raise ValueError('Full evaluation analysis did not pass')
            state.update(stage='completed', finished_unix=time.time(), report='analysis/report.md')
            persist()
        except BaseException:
            state.update(stage='failed', error=traceback.format_exc())
            for _, child in active.values():
                if child.poll() is None:
                    child.terminate()
            for _, child in active.values():
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
            persist()
            raise
        finally:
            for handle in handles:
                handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'worker', 'control'))
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--extension', type=Path)
    parser.add_argument('--model', default='base')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out = args.output.resolve()
    extension = (args.extension or out / EXTENSION).resolve()
    if args.action == 'prepare':
        result = prepare(out, extension)
        print({'reports': result['counts'], 'reuse': result['reused_model_reports'],
               'fresh': result['fresh_model_reports']}, flush=True)
    elif args.action == 'worker':
        worker(out, extension, args.model, args.device)
    else:
        control(out, extension)


if __name__ == '__main__':
    main()
