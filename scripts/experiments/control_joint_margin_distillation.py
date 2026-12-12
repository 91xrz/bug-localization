"""Run a bounded joint-margin study on fixed Max heads, then lock and test once."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from evaluate_max_margin_distillation import checked, digest, locked, metric_values, read, save
from bug_localization.snapshot import sha256_file

DEFAULT = ROOT / 'results/joint_margin_distillation/20261204_v1'


def trial_name(seed, learning_rate):
    return f'seed{seed}_lr{learning_rate:.0e}'


def choose_setting(candidates):
    if not candidates:
        raise ValueError('No development candidates')
    return max(candidates, key=lambda r: (r['mean_C_Top1'], r['mean_C_MAP@10'],
                                          -r['epoch'], -r['learning_rate']))


def baseline_summaries(out, cfg):
    summaries = []
    for seed in cfg['seeds']:
        rows = read(out / 'data' / f'seed{seed}' / 'validation.json')
        if len(rows) != 400 or any(r['fixed_max_seed'] != seed or r['split'] != 'validation' for r in rows):
            raise ValueError('Development baseline identity changed')
        values = {stage: [metric_values(r[key], r['gold']) for r in rows]
                  for stage, key in [('Max', 'max_order'), ('C', 'baseline_final_order')]}
        summary = {'seed': seed, 'reports': len(rows), 'rows_sha256': digest(rows),
                   'methods': {stage: {k: statistics.mean(v[k] for v in values[stage])
                                       for k in values[stage][0]} for stage in values},
                   'fixed_max_student_sha256': rows[0]['fixed_max_student_sha256'],
                   'fixed_max_source_selection_sha256': rows[0]['fixed_max_source_selection_sha256']}
        path = out / 'baselines' / f'validation_seed{seed}.json'
        if path.exists() and read(path) != summary:
            raise ValueError('Current pipeline baseline changed')
        save(path, summary)
        summaries.append(summary)
    return summaries


def select(out):
    from train_joint_margin_distillation import verify
    protocol = verify(out)
    cfg = protocol['config']
    baselines = baseline_summaries(out, cfg)
    candidates = [{'kind': 'base', 'epoch': 0, 'learning_rate': 0.,
                   'mean_C_Top1': statistics.mean(b['methods']['C']['Top1'] for b in baselines),
                   'mean_C_MAP@10': statistics.mean(b['methods']['C']['MAP@10'] for b in baselines),
                   'validation_labels': [], 'interpretation': 'Existing fixed distilled Max plus original0.6B joint.'}]
    for seed in cfg['seeds']:
        initial = set()
        for lr in cfg['learning_rates']:
            folder = out / 'trials' / trial_name(seed, lr)
            if read(folder / 'summary.json')['status'] != 'completed':
                raise ValueError('Cannot select before every frozen trial completes')
            p = read(folder / 'protocol.json')
            if p['protocol_sha256'] != sha256_file(out / 'protocol.json'):
                raise ValueError('Trial belongs to another protocol')
            initial.add(p['initial_adapter_sha256'])
        if len(initial) != 1:
            raise ValueError('Learning-rate trials did not share adapter initialization')
        for epoch in range(1, cfg['epochs'] + 1):
            hashes = {sha256_file(out / 'trials' / trial_name(seed, lr) / f'epoch{epoch}_order.json')
                      for lr in cfg['learning_rates']}
            if len(hashes) != 1:
                raise ValueError('Learning-rate trials used different report orders')
    for lr in cfg['learning_rates']:
        for epoch in range(1, cfg['epochs'] + 1):
            labels = [f'{trial_name(s, lr)}_epoch{epoch}' for s in cfg['seeds']]
            summaries = [read(out / 'evaluations' / label / 'summary.json') for label in labels]
            for seed, base, summary in zip(cfg['seeds'], baselines, summaries, strict=True):
                if summary['reports'] != 400:
                    raise ValueError('Incomplete development evaluation')
                for stage in ('Max', 'C'):
                    for metric, value in base['methods'][stage].items():
                        if abs(summary['baseline_methods'][stage][metric] - value) > 1e-12:
                            raise ValueError('Development baseline metric changed')
                if any(abs(summary['methods']['C'][k] - base['methods']['C'][k]) > 1e-12
                       for k in ('Top10', 'Recall@10')):
                    raise ValueError('Joint scoring changed the fixed head')
            candidates.append({'kind': 'student', 'epoch': epoch, 'learning_rate': lr,
                'mean_C_Top1': statistics.mean(s['methods']['C']['Top1'] for s in summaries),
                'mean_C_MAP@10': statistics.mean(s['methods']['C']['MAP@10'] for s in summaries),
                'validation_labels': labels})
    selected = choose_setting(candidates)
    best_student = choose_setting([c for c in candidates if c['kind'] == 'student'])
    models = []
    for seed, baseline in zip(cfg['seeds'], baselines, strict=True):
        name = trial_name(seed, best_student['learning_rate'])
        adapter = out / 'trials' / name / f"epoch{best_student['epoch']}"
        manifest = read(out / 'evaluations' / f"{name}_epoch{best_student['epoch']}" / 'manifest.json')
        models.append({'seed': seed, 'trial': name, 'adapter_path': str(adapter.resolve()),
                       'adapter_sha256': sha256_file(adapter / 'adapter.safetensors'),
                       'joint_student_sha256': manifest['student_sha256'],
                       'fixed_max_student_sha256': baseline['fixed_max_student_sha256'],
                       'fixed_max_source_selection_sha256': baseline['fixed_max_source_selection_sha256']})
    result = {'selected': selected, 'best_student': best_student, 'models': models, 'candidates': candidates,
              'baseline': candidates[0], 'selection_policy': cfg['selection_policy'],
              'target_top1_gain': cfg['target_top1_gain'],
              'protocol_sha256': sha256_file(out / 'protocol.json')}
    path = out / 'selection_locked.json'
    if path.exists():
        old = read(path)
        if any(old[k] != v for k, v in result.items()):
            raise ValueError('The locked development selection changed')
        return old
    save(path, {**result, 'locked_unix': time.time()})
    return read(path)


def control(out):
    from train_joint_margin_distillation import verify
    cfg = verify(out)['config']
    profile = read(out / 'profiles/initial/summary.json')
    if profile['status'] != 'passed':
        raise ValueError('Real-model gradient and save-reload preflight must pass')
    baseline_summaries(out, cfg)
    (out / 'logs').mkdir(exist_ok=True)
    with locked(out / 'controller.lock', nonblocking=True):
        env = {**os.environ, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
               'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'}
        state = {'stage': 'training_and_validation', 'pid': os.getpid(), 'started_unix': time.time(), 'jobs': {}}
        active, handles = {}, []

        def update():
            state['updated_unix'] = time.time()
            state['trials'] = {p.parent.name: read(p) for p in (out / 'trials').glob('*/status.json')}
            save(out / 'status.json', state)

        def launch(gpu, item):
            name, cmd = item
            log = (out / 'logs' / f'{name}.log').open('a')
            handles.append(log)
            child = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                     stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = (name, child)
            state['jobs'][name] = {'pid': child.pid, 'physical_gpu': gpu, 'started_unix': time.time()}
            update()
            print('started', name, 'gpu', gpu, 'pid', child.pid, flush=True)

        def schedule(queues):
            for gpu, items in queues.items():
                if items:
                    launch(gpu, items.pop(0))
            while active:
                for gpu, (name, child) in list(active.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    state['jobs'][name].update(exit_code=code, finished_unix=time.time())
                    del active[gpu]
                    if code:
                        raise RuntimeError(f'{name} failed; see logs/{name}.log')
                    print('completed', name, flush=True)
                    if queues[gpu]:
                        launch(gpu, queues[gpu].pop(0))
                update()
                if active:
                    time.sleep(10)

        try:
            queues = {gpu: [(f'train_seed{seed}', [sys.executable, '-u',
                      str(ROOT / 'scripts/experiments/train_joint_margin_distillation.py'), 'seed',
                      '--output', str(out), '--seed', str(seed), '--device', 'cuda:0'])]
                      for gpu, seed in enumerate(cfg['seeds'])}
            schedule(queues)
            state['stage'] = 'selection'
            update()
            selection = select(out)
            state['stage'] = 'locked_test_evaluation'
            state['selection'] = selection['selected']
            update()
            queues = {}
            for gpu, model in enumerate(selection['models']):
                seed = model['seed']
                name = f'test_seed{seed}'
                queues[gpu] = [(name, [sys.executable, '-u',
                    str(ROOT / 'scripts/experiments/evaluate_joint_margin_distillation.py'),
                    '--output', str(out), '--split', 'test', '--seed', str(seed), '--label', name,
                    '--adapter', model['adapter_path'], '--device', 'cuda:0'])]
            schedule(queues)
            state['stage'] = 'analysis'
            update()
            subprocess.run([sys.executable, str(ROOT / 'scripts/analysis/analyze_joint_margin_distillation.py'),
                            '--output', str(out)], cwd=ROOT, check=True)
            if read(out / 'analysis/summary.json')['status'] != 'completed' or (
                    read(out / 'analysis/independent_audit.json')['status'] != 'passed'):
                raise ValueError('Final analysis/audit did not pass')
            state.update(stage='completed', finished_unix=time.time(), report='analysis/report.md')
            update()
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
            update()
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--select-only', action='store_true')
    args = parser.parse_args()
    if args.select_only:
        print(select(args.output.resolve()))
    else:
        control(args.output.resolve())
