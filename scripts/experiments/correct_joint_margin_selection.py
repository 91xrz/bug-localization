"""Apply the declared development tie-break with exact counts, preserving the old run."""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from evaluate_joint_margin_distillation import checked, digest, fused_order, locked, read, require, save
from bug_localization.snapshot import sha256_file

DEFAULT = ROOT / 'results/joint_margin_distillation/20261204_v1'


def exact_metrics(order, gold):
    gold = set(gold)
    require(gold and len(order) == len(set(order)), 'Invalid ranking or labels')
    hits = [i for i, p in enumerate(order[:10], 1) if p in gold]
    return Fraction(int(1 in hits)), sum((Fraction(i, rank) for i, rank in enumerate(hits, 1)), Fraction()) / len(gold)


def choose_setting(candidates):
    return max(candidates, key=lambda c: (Fraction(c['mean_C_Top1_exact']),
                Fraction(c['mean_C_MAP@10_exact']), -c['epoch'], -c['learning_rate']))


def immutable(path, value):
    if path.exists():
        require(read(path) == value, 'Existing corrected artifact differs: ' + str(path))
    else:
        save(path, value)


def prepare(source, out):
    from train_joint_margin_distillation import verify
    protocol = verify(source)
    cfg = protocol['config']
    previous = read(source / 'selection_locked.json')
    require(previous['protocol_sha256'] == sha256_file(source / 'protocol.json'), 'Original selection changed')
    ledger = {}

    def track(path, expected=None):
        path = Path(path).resolve()
        actual = sha256_file(path)
        require(expected is None or actual == expected, 'Source checksum differs: ' + str(path))
        ledger[str(path)] = actual
        return actual

    for path in (Path(__file__), source / 'protocol.json', source / 'selection_locked.json',
                 ROOT / 'scripts/experiments/evaluate_joint_margin_distillation.py',
                 ROOT / 'scripts/analysis/analyze_joint_margin_distillation.py'):
        track(path)
    rows_by_seed, base_metrics, identities = {}, [], {}
    for seed in cfg['seeds']:
        path = source / 'data' / f'seed{seed}' / 'validation.json'
        track(path)
        rows = read(path)
        require(len(rows) == 400 and all(r['split'] == 'validation' for r in rows), 'Expected development400')
        rows_by_seed[seed] = rows
        identities[seed] = {k: rows[0][k] for k in
                           ('fixed_max_student_sha256', 'fixed_max_source_selection_sha256')}
        for row in rows:
            base_metrics.append(exact_metrics(row['baseline_final_order'], row['gold']))

    def candidate(kind, epoch, lr, values, labels, hits):
        top1 = sum((v[0] for v in values), Fraction()) / len(values)
        ap = sum((v[1] for v in values), Fraction()) / len(values)
        return {'kind': kind, 'epoch': epoch, 'learning_rate': lr,
                'mean_C_Top1': float(top1), 'mean_C_MAP@10': float(ap),
                'mean_C_Top1_exact': str(top1), 'mean_C_MAP@10_exact': str(ap),
                'validation_labels': labels, 'per_seed_hits': hits, 'reports_per_seed': 400}

    candidates = [candidate('base', 0, 0., base_metrics, [],
                            [sum(int(exact_metrics(r['baseline_final_order'], r['gold'])[0]) for r in rows_by_seed[s])
                             for s in cfg['seeds']])]
    manifests = {}
    for lr in cfg['learning_rates']:
        for epoch in range(1, cfg['epochs'] + 1):
            values, labels, counts = [], [], []
            for seed in cfg['seeds']:
                label = f'seed{seed}_lr{lr:.0e}_epoch{epoch}'
                labels.append(label)
                folder = source / 'evaluations' / label
                manifest = read(folder / 'manifest.json')
                track(folder / 'manifest.json')
                manifests[label] = manifest
                rows = rows_by_seed[seed]
                require(manifest['rows_sha256'] == digest(rows) and manifest['seed'] == seed
                        and manifest['split'] == 'validation', 'Candidate manifest changed')
                require(manifest['protocol_sha256'] == sha256_file(source / 'protocol.json'), 'Candidate protocol changed')
                md = digest(manifest)
                seed_values = []
                for row in rows:
                    path = folder / 'cases' / f"{row['position']:04d}.json"
                    checksum = path.with_suffix('.sha256').read_text().strip()
                    case = checked(path, checksum)
                    track(path, checksum)
                    require(case['id'] == row['id'] and case['row_sha256'] == digest(row)
                            and case['manifest_sha256'] == md, 'Candidate report identity differs')
                    scores = {v['file_path']: v['score'] for v in case['joint_scores']}
                    require(len(scores) == len(case['joint_scores']), 'Duplicate candidate joint scores')
                    order = fused_order(row, scores)
                    require(case['orders'] == {'Max': row['max_order'], 'C': order}, 'Candidate fusion differs')
                    measured = exact_metrics(order, row['gold'])
                    require(int(measured[0]) == case['metrics']['C']['Top1']
                            and abs(float(measured[1]) - case['metrics']['C']['MAP@10']) < 1e-12,
                            'Candidate metrics do not reproduce')
                    seed_values.append(measured)
                summary = read(folder / 'summary.json')
                track(folder / 'summary.json')
                hits = sum(int(v[0]) for v in seed_values)
                require(summary['reports'] == 400 and summary['top1_hits']['C'] == hits, 'Candidate hit count differs')
                counts.append(hits)
                values.extend(seed_values)
            candidates.append(candidate('student', epoch, lr, values, labels, counts))
    selected = choose_setting(candidates)
    best = choose_setting([c for c in candidates if c['kind'] == 'student'])
    models = []
    for seed in cfg['seeds']:
        trial = f"seed{seed}_lr{best['learning_rate']:.0e}"
        adapter = source / 'trials' / trial / f"epoch{best['epoch']}"
        adapter_sha = track(adapter / 'adapter.safetensors')
        models.append({'seed': seed, 'trial': trial, 'adapter_path': str(adapter.resolve()),
                       'adapter_sha256': adapter_sha,
                       'joint_student_sha256': manifests[f"{trial}_epoch{best['epoch']}"]['student_sha256'],
                       **identities[seed]})
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / 'protocol.json'
    if protocol_path.exists():
        require(sha256_file(protocol_path) == sha256_file(source / 'protocol.json'), 'Protocol copy changed')
    else:
        shutil.copyfile(source / 'protocol.json', protocol_path)
    data_link = out / 'data'
    if data_link.exists():
        require(data_link.resolve() == (source / 'data').resolve(), 'Data link differs')
    else:
        data_link.symlink_to((source / 'data').resolve(), target_is_directory=True)
    selection = {'selected': selected, 'best_student': best, 'models': models, 'candidates': candidates,
                 'baseline': candidates[0], 'selection_policy': cfg['selection_policy'],
                 'target_top1_gain': cfg['target_top1_gain'], 'protocol_sha256': sha256_file(protocol_path),
                 'original_selection_sha256': sha256_file(source / 'selection_locked.json'),
                 'correction_reason': 'The original selector compared float means 0.68 and 0.6799999999999999 '
                    'as unequal despite identical544/800 development hits. Rebuild exact rational Top1 and AP '
                    'from development-only predictions and apply the already-declared MAP tie-break. '
                    'No training or test results enter this correction.'}
    selection_path = out / 'selection_locked.json'
    if selection_path.exists():
        old = read(selection_path)
        require(all(old[k] == v for k, v in selection.items()), 'Corrected selection changed')
    else:
        save(selection_path, {**selection, 'locked_unix': time.time()})
    correction = {'source_output': str(source.resolve()), 'output': str(out.resolve()),
                  'files_sha256': ledger, 'original_protocol_sha256': sha256_file(protocol_path),
                  'corrected_selection_sha256': sha256_file(selection_path),
                  'development_case_checks': 4800, 'selection_policy': 'Exact rational Top1, exact rational MAP, earlier epoch, smaller LR.',
                  'original_results_preserved': True, 'reason': selection['correction_reason']}
    immutable(out / 'correction_protocol.json', correction)
    save(out / 'status.json', {'stage': 'prepared', 'selected': selected, 'updated_unix': time.time()})
    print('corrected selection', best, flush=True)


def run(source, out):
    prepare(source, out)
    correction = read(out / 'correction_protocol.json')
    for p, checksum in correction['files_sha256'].items():
        require(sha256_file(Path(p)) == checksum, 'Corrected source changed: ' + p)
    models = read(out / 'selection_locked.json')['models']
    children, handles = [], []
    started = time.time()
    with locked(out / 'control.lock'):
        try:
            (out / 'logs').mkdir(exist_ok=True)
            for gpu, model in enumerate(models):
                seed = model['seed']
                log = (out / 'logs' / f'test_seed{seed}.log').open('a')
                handles.append(log)
                child = subprocess.Popen([sys.executable, '-u',
                    str(ROOT / 'scripts/experiments/evaluate_joint_margin_distillation.py'),
                    '--output', str(out), '--split', 'test', '--seed', str(seed),
                    '--adapter', model['adapter_path'], '--label', f'test_seed{seed}', '--device', 'cuda:0'],
                    cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4',
                                  'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'},
                    stdout=log, stderr=subprocess.STDOUT)
                children.append(child)
            while True:
                codes = [p.poll() for p in children]
                progress = {str(m['seed']): read(out / 'evaluations' / f"test_seed{m['seed']}" / 'progress.json')
                            for m in models if (out / 'evaluations' / f"test_seed{m['seed']}" / 'progress.json').exists()}
                save(out / 'status.json', {'stage': 'corrected_test_evaluation', 'started_unix': started,
                     'updated_unix': time.time(), 'exit_codes': codes, 'progress': progress})
                require(not any(c is not None and c != 0 for c in codes), 'Corrected evaluation worker failed')
                if all(c == 0 for c in codes):
                    break
                time.sleep(10)
            subprocess.run([sys.executable, str(ROOT / 'scripts/analysis/analyze_joint_margin_distillation.py'),
                            '--output', str(out)], cwd=ROOT, check=True)
            require(read(out / 'analysis/independent_audit.json')['status'] == 'passed', 'Corrected audit failed')
            save(out / 'status.json', {'stage': 'completed', 'started_unix': started, 'finished_unix': time.time(),
                                     'report': 'analysis/report.md'})
        except BaseException:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            save(out / 'status.json', {'stage': 'failed', 'error': traceback.format_exc(), 'updated_unix': time.time()})
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run'))
    parser.add_argument('--source', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    out = (args.output or source / 'selection_correction_20261204').resolve()
    (prepare if args.command == 'prepare' else run)(source, out)
