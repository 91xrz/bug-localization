"""Archive training predictions for the already selected full distilled models.

This adds no training or model selection. Existing frozen experiment files are
read-only inputs; all new predictions live in a separate completion directory.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.snapshot import sha256_file
from evaluate_joint_margin_distillation import (digest, evaluate, locked, read,
    require, save, seed_number, student_fingerprint, summarize, verify_loaded_adapter)

DEFAULT_SOURCE = ROOT / 'results/joint_margin_distillation/20261204_v1/selection_correction_20261204'
DEFAULT_OUTPUT = DEFAULT_SOURCE.parent / 'freeze_completion_20261204'


def prepare(source, output):
    from train_joint_margin_distillation import verify
    protocol = verify(source)
    selection = read(source / 'selection_locked.json')
    require(selection['protocol_sha256'] == sha256_file(source / 'protocol.json'), 'Source selection protocol differs')
    require(selection['selected']['learning_rate'] == 5e-5 and selection['selected']['epoch'] == 2,
            'Expected the corrected development-selected joint checkpoint')
    models = selection['models']
    require([m['seed'] for m in models] == [20261203, 20261204], 'Expected both fixed seeds')
    files = [Path(__file__), source / 'protocol.json', source / 'selection_locked.json',
             source / 'correction_protocol.json', ROOT / 'scripts/experiments/evaluate_joint_margin_distillation.py']
    for model in models:
        seed = model['seed']
        path = source / 'data' / f'seed{seed}' / 'train.json'
        rows = read(path)
        require(len(rows) == 600 and len({r['id'] for r in rows}) == 600, 'Expected600 unique training reports')
        require(all(r['split'] == 'train' and r['fixed_max_seed'] == seed and
                    r['fixed_max_student_sha256'] == model['fixed_max_student_sha256'] and
                    r['fixed_max_source_selection_sha256'] == model['fixed_max_source_selection_sha256']
                    for r in rows), 'Train input or fixed Max differs from selected model')
        adapter = Path(model['adapter_path'])
        require(sha256_file(adapter / 'adapter.safetensors') == model['adapter_sha256'], 'Selected adapter changed')
        files.extend([path, adapter / 'adapter.safetensors', adapter / 'adapter_config.json'])
    output.mkdir(parents=True, exist_ok=True)
    for name in ('protocol.json', 'selection_locked.json'):
        destination = output / name
        if destination.exists():
            require(sha256_file(destination) == sha256_file(source / name), 'Existing protocol or selection copy differs')
        else:
            shutil.copyfile(source / name, destination)
    data = output / 'data'
    if data.exists():
        require(data.resolve() == (source / 'data').resolve(), 'Completion data path differs')
    else:
        data.symlink_to((source / 'data').resolve(), target_is_directory=True)
    completion = {'scope': 'Training predictions for archival only; no training, hyperparameter tuning, or selection.',
                  'source': str(source.resolve()), 'output': str(output.resolve()),
                  'selected': selection['selected'], 'models': models, 'reports_per_seed': 600,
                  'files_sha256': {str(p.resolve()): sha256_file(p) for p in files}}
    manifest = output / 'completion_protocol.json'
    if manifest.exists():
        require(read(manifest) == completion, 'Existing completion protocol differs')
    else:
        save(manifest, completion)
    return protocol, completion


def worker(source, output, seed, device):
    import torch
    from train_c_lora import load_adapter
    from train_joint_margin_distillation import load_model
    protocol, completion = prepare(source, output)
    torch.set_num_threads(4)
    model = next(m for m in completion['models'] if m['seed'] == seed)
    adapter = Path(model['adapter_path'])
    rows = read(output / 'data' / f'seed{seed}' / 'train.json')
    rr = load_model(output, device)
    load_adapter(rr, adapter)
    rr._joint_adapter_path = str(adapter.resolve())
    verify_loaded_adapter(rr, adapter)
    require(student_fingerprint(rr) == model['joint_student_sha256'], 'Loaded model differs from selected model')
    label = f'train_seed{seed}'
    folder = output / 'evaluations' / label
    save(folder / 'selected_model.json', {'seed': seed, 'model': model,
        'selection_sha256': sha256_file(output / 'selection_locked.json'),
        'completion_protocol_sha256': sha256_file(output / 'completion_protocol.json')})
    result = evaluate(rr, rows, output, label, device, protocol['config'], seed)
    require(result['reports'] == 600 and result['student_sha256'] == model['joint_student_sha256'],
            'Training prediction summary differs from selected model')
    print({'seed': seed, 'reports': result['reports'], 'metrics': result['methods']['C']}, flush=True)


def audit(output):
    completion = read(output / 'completion_protocol.json')
    for path, expected in completion['files_sha256'].items():
        require(sha256_file(Path(path)) == expected, 'Completion source changed: ' + path)
    outputs, models = {}, {}
    for model in completion['models']:
        seed = model['seed']
        rows = read(output / 'data' / f'seed{seed}' / 'train.json')
        folder = output / 'evaluations' / f'train_seed{seed}'
        manifest = read(folder / 'manifest.json')
        require(manifest['student_sha256'] == model['joint_student_sha256'] and manifest['split'] == 'train'
                and manifest['rows_sha256'] == digest(rows), 'Archived prediction model or split differs')
        paths = sorted((folder / 'cases').glob('*.json'))
        require(len(paths) == len(rows) == 600, 'Missing or extra training cases')
        cases = []
        for row in rows:
            path = folder / 'cases' / f"{row['position']:04d}.json"
            checksum = sha256_file(path)
            require(checksum == path.with_suffix('.sha256').read_text().strip(), 'Prediction checksum differs')
            case = read(path)
            require(case['id'] == row['id'] and case['row_sha256'] == digest(row), 'Prediction identity differs')
            require(case['orders']['Max'] == row['max_order'] and case['max_scores'] == row['max_scores']
                    and case['prior'] == row['prior'], 'Frozen Max or prior changed')
            require(set(case['orders']['C'][:10]) == set(row['head']) and
                    case['orders']['C'][10:] == row['max_order'][10:], 'Fixed head or tail changed')
            for metric in ('Top10', 'Recall@10'):
                require(case['metrics']['C'][metric] == case['baseline_metrics']['C'][metric],
                        'Membership metric changed')
            outputs[str(path.relative_to(output))] = checksum
            cases.append(case)
        summary = read(folder / 'summary.json')
        recomputed = summarize(cases)
        require(all(summary[k] == v for k, v in recomputed.items()), 'Training summary does not reproduce')
        models[str(seed)] = {'reports': len(rows), 'student_sha256': model['joint_student_sha256'],
                             'metrics': summary['methods']['C'], 'top1_hits': summary['top1_hits']['C']}
        for name in ('manifest.json', 'summary.json', 'selected_model.json'):
            outputs[str((folder / name).relative_to(output))] = sha256_file(folder / name)
    save(output / 'completion_audit.json', {'status': 'passed', 'model_reports': 1200,
        'checked_unix': time.time(), 'models': models, 'files_sha256': outputs,
        'completion_protocol_sha256': sha256_file(output / 'completion_protocol.json')})
    return models


def run(source, output):
    children, handles = [], []
    output.mkdir(parents=True, exist_ok=True)
    with locked(output / 'control.lock'):
        started = time.time()
        try:
            save(output / 'status.json', {'stage': 'preparing', 'started_unix': started})
            _, completion = prepare(source, output)
            (output / 'logs').mkdir(exist_ok=True)
            for gpu, model in enumerate(completion['models']):
                seed = model['seed']
                handle = (output / 'logs' / f'train_seed{seed}.log').open('a')
                handles.append(handle)
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                    '--source', str(source), '--output', str(output), '--seed', str(seed), '--device', 'cuda:0'],
                    cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4',
                    'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'},
                    stdout=handle, stderr=subprocess.STDOUT)
                children.append(child)
            while True:
                codes = [p.poll() for p in children]
                progress = {}
                for model in completion['models']:
                    path = output / 'evaluations' / f"train_seed{model['seed']}" / 'progress.json'
                    if path.exists():
                        progress[str(model['seed'])] = read(path)
                save(output / 'status.json', {'stage': 'predicting_train_for_archive', 'started_unix': started,
                    'updated_unix': time.time(), 'exit_codes': codes, 'progress': progress})
                require(not any(c is not None and c != 0 for c in codes), 'Training prediction worker failed; see logs')
                if all(c == 0 for c in codes):
                    break
                time.sleep(10)
            models = audit(output)
            save(output / 'status.json', {'stage': 'completed', 'started_unix': started,
                'finished_unix': time.time(), 'models': models, 'audit': 'completion_audit.json'})
        except BaseException:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            save(output / 'status.json', {'stage': 'failed', 'error': traceback.format_exc(), 'updated_unix': time.time()})
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'worker', 'audit'))
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=seed_number)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.command == 'run':
        run(source, output)
    elif args.command == 'worker':
        require(args.seed in (20261203, 20261204), 'Worker requires a selected seed')
        worker(source, output, args.seed, args.device)
    else:
        print(audit(output))
