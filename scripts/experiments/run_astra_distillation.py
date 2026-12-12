"""Prepare and run a matched Astra versus8B teacher distillation experiment."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis')]
from run_head_distillation import read, save, now, verify
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/astra_distillation_20261128.json'
INPUT_FIELDS = ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha',
                'query_sha256', 'labels_sha256', 'query', 'head', 'tail', 'documents', 'baseline_scores', 'gold')


def prepare(out):
    cfg = read(CONFIG)
    source, reference = ROOT / cfg['source_dataset'], ROOT / cfg['reference_experiment']
    manifest = read(source / 'manifest.json')
    teacher_audit = read(ROOT / cfg['teacher_run'] / 'independent_audit.json')
    if teacher_audit['status'] != 'passed' or sha256_file(source / 'manifest.json') != teacher_audit['dataset_manifest_sha256']:
        raise ValueError('Astra teacher dataset audit changed')
    for path, checksum in manifest['files_sha256'].items():
        if sha256_file(source / path) != checksum:
            raise ValueError('Teacher dataset file changed: ' + path)
    data_protocol = read(source / 'protocol.json')
    for path, checksum in data_protocol['files_sha256'].items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError('Teacher dataset dependency changed: ' + path)
    old_protocol = read(reference / 'protocol.json')
    match_keys = ('model_path', 'input_tokens', 'microbatch_tokens', 'rank', 'alpha', 'learning_rate',
                  'epochs', 'accumulate_reports', 'seed', 'teacher_weight', 'protection_weight', 'fusion_weights')
    for key in match_keys:
        if data_protocol['config'][key] != old_protocol['config'][key]:
            raise ValueError('Training setting no longer matches prior study: ' + key)
    comparisons = {}
    for split in ('train', 'validation'):
        old, new = read(reference / 'data' / (split+'.json')), read(source / 'data' / (split+'.json'))
        if [r['id'] for r in old] != [r['id'] for r in new]:
            raise ValueError('Report selection changed')
        for a, b in zip(old, new, strict=True):
            if a['upstream_ok']:
                if any(a[k] != b[k] for k in INPUT_FIELDS):
                    raise ValueError('Non-teacher input changed: ' + a['id'])
            elif a['position'] != 308 or b['head'] or b['documents']:
                raise ValueError('Unexpected upstream-failure difference')
        eligible = lambda r: 0 < sum(p in set(r['gold']) for p in r['head']) < len(r['head'])
        if [r['id'] for r in old if eligible(r)] != [r['id'] for r in new if eligible(r)]:
            raise ValueError('Training eligibility changed')
        comparisons[split] = {'reports': len(new), 'eligible': sum(eligible(r) for r in new),
                              'old_teacher_available_eligible': sum(eligible(r) and r['teacher_ok'] for r in old),
                              'astra_teacher_available_eligible': sum(eligible(r) and r['teacher_ok'] for r in new),
                              'teacher_order_changed': sum(a.get('teacher_ranks') != b.get('teacher_ranks') for a, b in zip(old, new))}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'data').mkdir()
    for split in ('train', 'validation'):
        shutil.copy2(source / 'data' / (split+'.json'), out / 'data' / (split+'.json'))
    for name in ('test_inputs.json', 'test_labels.json', 'test_source_protocol.json', 'test_baseline_verification.json'):
        shutil.copy2(reference / name, out / name)
    save(out / 'matched_data_audit.json', {'status': 'passed', 'comparisons': comparisons,
        'exception': 'Failure308 has restored raw report/labels for traceability, but no head/code and no training loss in either study.',
        'teacher_availability_is_part_of_change': True})
    runtime = copy.deepcopy(data_protocol['config'])
    runtime.update(output=str(out.resolve()), arms=['distill_raw', 'distill_guarded'],
                   source_teacher_model='gpt-6-astra', selection=cfg['selection_policy'],
                   test_policy=cfg['evaluation_policy'], optimization_policy='Keep4096 and unmerged adapters for matched teacher comparison; measure fresh inference.')
    files = [CONFIG, Path(__file__), source / 'manifest.json', source / 'protocol.json',
             ROOT / cfg['teacher_run'] / 'independent_audit.json',
             ROOT / 'scripts/experiments/run_head_distillation.py', ROOT / 'scripts/experiments/train_c_lora.py',
             ROOT / 'src/bug_localization/head_distillation.py', ROOT / 'src/bug_localization/reranking.py',
             ROOT / 'configs/retrieval/reranker.json', out / 'data/train.json', out / 'data/validation.json',
             out / 'test_inputs.json', out / 'test_labels.json', out / 'test_source_protocol.json',
             out / 'test_baseline_verification.json', out / 'matched_data_audit.json']
    for name in cfg['matched_reference_trials']:
        files.append(reference / 'trials' / name / 'protocol.json')
        for epoch in (1, 2):
            files.extend([reference / 'trials' / name / f'validation_epoch{epoch}.json',
                          reference / 'trials' / name / f'epoch{epoch}/adapter/adapter_config.json',
                          reference / 'trials' / name / f'epoch{epoch}/adapter/adapter.safetensors'])
    save(out / 'protocol.json', {'config': runtime, 'experiment': cfg,
        'source_teacher_manifest_sha256': sha256_file(source / 'manifest.json'),
        'training_projects': data_protocol['training_projects'], 'validation_projects': data_protocol['validation_projects'],
        'counts': {'train': 333, 'validation': 167}, 'historical_transfer_reports': 77,
        'files_sha256': {str(p.resolve()): sha256_file(p) for p in files}, 'source_hashes': {},
        'created_at': now(), 'scope': 'Teacher replacement experiment; historical77 already observed, excluded from this training/selection.'})
    save(out / 'status.json', {'stage': 'prepared', 'updated_at': now(), 'teacher_target_count': 312})
    print({'prepared': str(out), 'matched_data_audit': comparisons}, flush=True)


def train(out):
    protocol = verify(out)
    processes, handles = {}, []
    for trial in protocol['experiment']['trials']:
        if (out / 'trials' / trial['name']).exists():
            raise FileExistsError('Refuse to overwrite ' + trial['name'])
    for trial in protocol['experiment']['trials']:
        command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/experiments/run_head_distillation.py'),
                   'train', '--output', str(out), '--name', trial['name'], '--arm', trial['arm'], '--device', f"cuda:{trial['gpu']}"]
        handle = (out / (trial['name']+'.log')).open('a')
        handles.append(handle)
        proc = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        processes[trial['name']] = {'process': proc, 'command': command, 'gpu': trial['gpu'], 'started_unix': time.time()}
        print('started', trial['name'], 'GPU', trial['gpu'], 'PID', proc.pid, flush=True)
    save(out / 'workers.json', {name: {k: v for k, v in row.items() if k != 'process'} | {'pid': row['process'].pid}
         for name, row in processes.items()})
    try:
        while True:
            codes = {name: r['process'].poll() for name, r in processes.items()}
            if any(code not in (None, 0) for code in codes.values()):
                save(out / 'status.json', {'stage': 'training_error', 'returncodes': codes, 'updated_at': now()})
                raise RuntimeError('An Astra training arm failed')
            if all(code == 0 for code in codes.values()):
                break
            progress = {name: read(out / 'trials' / name / 'status.json') if (out / 'trials' / name / 'status.json').exists()
                        else {'stage': 'initializing'} for name in processes}
            save(out / 'status.json', {'stage': 'training', 'workers': progress, 'updated_at': now()})
            time.sleep(5)
        save(out / 'status.json', {'stage': 'training_completed', 'updated_at': now()})
    finally:
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train'))
    parser.add_argument('--output', type=Path, default=ROOT / read(CONFIG)['output'])
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else train)(args.output.resolve())
