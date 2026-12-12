"""Run the frozen four-trial Max study, lock validation selection, then test once."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.snapshot import sha256_file
from train_max_margin_distillation import DEFAULT, read, save, verify, trial_name


def choose_setting(candidates):
    if not candidates:
        raise ValueError('No validation candidates')
    return max(candidates, key=lambda r: (r['mean_C_Top1'], r['mean_C_MAP@10'],
                                          -r['epoch'], -r['learning_rate']))


def select(out):
    protocol = verify(out)
    cfg = protocol['config']
    baseline = read(out / 'evaluations/base_validation/summary.json')
    candidates = [{'kind': 'base', 'epoch': 0, 'learning_rate': 0.,
                   'mean_C_Top1': baseline['methods']['C']['Top1'],
                   'mean_C_MAP@10': baseline['methods']['C']['MAP@10'],
                   'validation_labels': ['base_validation']}]
    for seed in cfg['seeds']:
        initial = set()
        for lr in cfg['learning_rates']:
            folder = out / 'trials' / trial_name(seed, lr)
            if read(folder / 'summary.json')['status'] != 'completed':
                raise ValueError('Cannot select before all frozen trials complete')
            p = read(folder / 'protocol.json')
            if p['protocol_sha256'] != sha256_file(out / 'protocol.json'):
                raise ValueError('Trial used another experiment protocol')
            initial.add(p['initial_adapter_sha256'])
        if len(initial) != 1:
            raise ValueError('Learning-rate arms did not share initialization')
        for epoch in range(1, cfg['epochs'] + 1):
            hashes = {sha256_file(out / 'trials' / trial_name(seed, lr) / f'epoch{epoch}_order.json')
                      for lr in cfg['learning_rates']}
            if len(hashes) != 1:
                raise ValueError('Learning-rate arms used different report orders')
    for lr in cfg['learning_rates']:
        for epoch in range(1, cfg['epochs'] + 1):
            labels = [f'{trial_name(s, lr)}_epoch{epoch}' for s in cfg['seeds']]
            summaries = [read(out / 'evaluations' / label / 'summary.json') for label in labels]
            if any(r['reports'] != 400 for r in summaries):
                raise ValueError('Incomplete validation denominator')
            candidates.append({'kind': 'student', 'epoch': epoch, 'learning_rate': lr,
                 'mean_C_Top1': statistics.mean(r['methods']['C']['Top1'] for r in summaries),
                 'mean_C_MAP@10': statistics.mean(r['methods']['C']['MAP@10'] for r in summaries),
                 'validation_labels': labels})
    selected = choose_setting(candidates)
    best_student = choose_setting([c for c in candidates if c['kind'] == 'student'])
    models = []
    for seed in cfg['seeds']:
        name = trial_name(seed, best_student['learning_rate'])
        adapter = out / 'trials' / name / f"epoch{best_student['epoch']}"
        models.append({'seed': seed, 'trial': name, 'adapter_path': str(adapter),
                       'adapter_sha256': sha256_file(adapter / 'adapter.safetensors')})
    selection = {'selected': selected, 'best_student': best_student, 'models': models, 'candidates': candidates,
                 'selection_policy': cfg['selection_policy'], 'protocol_sha256': sha256_file(out / 'protocol.json')}
    path = out / 'selection_locked.json'
    if path.exists():
        previous = read(path)
        if any(previous[k] != selection[k] for k in selection):
            raise ValueError('The locked validation selection changed')
        return previous
    save(path, {**selection, 'locked_unix': time.time()})
    return read(path)


def final_report(out, selection):
    base = read(out / 'evaluations/base_test/summary.json')
    students = [read(out / 'evaluations' / f"test_seed{m['seed']}" / 'summary.json')
                for m in selection['models'] if m['adapter_path']]
    if base['reports'] != 1294 or any(s['reports'] != 1294 for s in students):
        raise ValueError('Incomplete final test denominator')
    named = [('原始0.6B', base)] + [(f"蒸馏0.6B，种子{m['seed']}", s)
              for m, s in zip([m for m in selection['models'] if m['adapter_path']], students, strict=True)]
    mean = {stage: {metric: statistics.mean(s['methods'][stage][metric] for s in students)
                   for metric in base['methods'][stage]} for stage in ('Max', 'C')} if students else base['methods']
    evidence = {'selection': selection, 'test_baseline': base, 'test_students': students,
                'student_seed_mean_methods': mean,
                'mean_minus_base': {stage: {k: mean[stage][k] - base['methods'][stage][k]
                                            for k in mean[stage]} for stage in mean},
                'scope': verify(out)['config']['test_policy']}
    save(out / 'analysis/final_report.json', evidence)
    lines = ['# Max分差蒸馏：600训练／400开发／1294测试', '',
             '训练100条难例＋500条其余报告；开发70条难例＋330条其余报告；测试228条难例＋1066条其余报告。', '',
             '难例为冻结原0.6B Max首位错误且冻结4B Max首位正确。纯Margin-MSE、每报告12对等权、全部600报告每轮各使用一次；联合评分始终使用原始0.6B。', '',
             '这是已观察语料的新冻结报告划分；重复身份、规范化正文与实际查询成组，不是跨项目或全新盲测。', '',
             f"开发选择：{json.dumps(selection['selected'], ensure_ascii=False)}", '',
             f"冻结的蒸馏测试设置：{json.dumps(selection['best_student'], ensure_ascii=False)}", '',
             '| 测试方案 | Max Top1 | 完整C Top1 | 完整C MAP@10 | Top10 | 难例完整C Top1 |',
             '|---|---:|---:|---:|---:|---:|']
    for name, s in named:
        lines.append(f"| {name} | {s['methods']['Max']['Top1']:.2%} | {s['methods']['C']['Top1']:.2%} | "
                     f"{s['methods']['C']['MAP@10']:.6f} | {s['methods']['C']['Top10']:.2%} | "
                     f"{s['groups']['hard']['methods']['C']['Top1']:.2%} |")
    if students:
        lines += ['', f"两种子平均最终Top1={mean['C']['Top1']:.2%}，相对基座变化"
                  f"={(mean['C']['Top1'] - base['methods']['C']['Top1']) * 100:+.3f}个百分点；"
                  f"MAP@10变化={mean['C']['MAP@10'] - base['methods']['C']['MAP@10']:+.6f}。该平均不是模型集成。"]
        if selection['selected']['kind'] == 'base':
            lines += ['', '开发阶段建议保留原始基座；仍按冻结规则评价最佳蒸馏设置，以完整呈现正面或负面的蒸馏结果。']
    else:
        lines += ['', '开发选择保留原始基座：本轮没有选择优于基座的蒸馏检查点。']
    lines += ['', '分组指标、每报告分数、原始Max/联合分与模型指纹保存在evaluations中；训练目标拟合探针与每轮顺序保存在trials中。',
              '所有测试报告均保留，原有上游失败计零；不依据测试结果追加训练或改变选定检查点。', '']
    (out / 'analysis/report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.output.resolve()
    cfg = verify(out)['config']
    if read(out / 'profiles/initial/summary.json')['status'] != 'passed':
        raise ValueError('The real-model gradient and adapter-reload preflight must pass')
    (out / 'logs').mkdir(exist_ok=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        state = {'stage': 'training_and_validation', 'pid': os.getpid(), 'started_unix': time.time(), 'jobs': {}}
        active, handles = {}, []

        def state_save():
            state['updated_unix'] = time.time()
            state['trials'] = {p.parent.name: read(p) for p in (out / 'trials').glob('*/status.json')}
            save(out / 'status.json', state)

        def evaluation(label, split, adapter=None):
            cmd = [sys.executable, '-u', str(ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py'),
                   '--output', str(out), '--split', split, '--label', label, '--device', 'cuda:0']
            if adapter:
                cmd += ['--adapter', adapter]
            return label, cmd

        def launch(gpu, job):
            name, cmd = job
            log = (out / 'logs' / (name + '.log')).open('a')
            handles.append(log)
            child = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                     stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = (name, child)
            state['jobs'][name] = {'pid': child.pid, 'physical_gpu': gpu, 'started_unix': time.time()}
            state_save()
            print('started', name, 'gpu', gpu, 'pid', child.pid, flush=True)

        def schedule(queues):
            for gpu, queue in queues.items():
                if queue:
                    launch(gpu, queue.pop(0))
            while active:
                for gpu, (name, child) in list(active.items()):
                    rc = child.poll()
                    if rc is None:
                        continue
                    state['jobs'][name].update(exit_code=rc, finished_unix=time.time())
                    del active[gpu]
                    if rc:
                        raise RuntimeError(f'{name} failed with exit{rc}; inspect logs/{name}.log')
                    print('completed', name, flush=True)
                    if queues[gpu]:
                        launch(gpu, queues[gpu].pop(0))
                state_save()
                if active:
                    time.sleep(10)

        try:
            queues = {0: [evaluation('base_validation', 'validation')], 1: []}
            for gpu, seed in enumerate(cfg['seeds']):
                queues[gpu].append((f'train_seed{seed}', [sys.executable, '-u',
                       str(ROOT / 'scripts/experiments/train_max_margin_distillation.py'), 'seed',
                       '--output', str(out), '--seed', str(seed), '--device', 'cuda:0']))
            schedule(queues)
            state['stage'] = 'selection'
            state_save()
            selection = select(out)
            state['stage'] = 'locked_test_evaluation'
            state_save()
            queues = {0: [evaluation('base_test', 'test')], 1: []}
            for gpu, model in enumerate([m for m in selection['models'] if m['adapter_path']]):
                queues[gpu].append(evaluation(f"test_seed{model['seed']}", 'test', model['adapter_path']))
            schedule(queues)
            final_report(out, selection)
            state.update(stage='completed', finished_unix=time.time(), report='analysis/report.md')
            state_save()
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
            state_save()
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    main()
