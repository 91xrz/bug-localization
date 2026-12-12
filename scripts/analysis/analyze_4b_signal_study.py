"""Freeze shared development choices and audit the bounded 4B signal experiment."""
import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments'), str(Path(__file__).parent)]
from run_4b_signal_study import verify_mining
from run_head_distillation import read, save, now
from analyze_4b_distillation import manual, independent_order, KEYS, evaluate as transfer_evaluate
from bug_localization.signal_distillation import screening_gate
from bug_localization.snapshot import sha256_file
from bug_localization.paired_statistics import inference

OUT = ROOT / 'results/head_distillation/20261201_4b_signal_v1'
NAMES = {'gold_control': '仅标签＋共同保护项', 'rank_teacher': '原排名蒸馏＋共同保护项',
         'focus_gold': '难例加权，仅标签', 'focus_teacher': '难例加权，Astra排名信号'}


def metrics(order, gold):
    return manual(order, gold) if gold else {k: 0. for k in KEYS}


def audit_predictions(rows, data, weights):
    if len(rows) != len(data['records']):
        raise ValueError('Prediction count differs')
    summaries = {str(w): {k: [] for k in ('Top1', 'MAP@10', 'Top10')} for w in weights}
    for row, record in zip(rows, data['records'], strict=True):
        if row['id'] != record['id'] or len(record['scores']) != len(row['head']) or not all(math.isfinite(x) for x in record['scores']):
            raise ValueError('Prediction identity or score count differs')
        for w in weights:
            ranking = independent_order(row, record['scores'], w) if row['upstream_ok'] else []
            m = metrics(ranking, row['gold'])
            for key in summaries[str(w)]:
                if abs(m[key] - record['metrics'][str(w)][KEYS[key]]) > 1e-12:
                    raise ValueError('Stored per-report metric differs from independent computation')
                summaries[str(w)][key].append(m[key])
    result = {w: {k: statistics.fmean(v) for k, v in values.items()} for w, values in summaries.items()}
    for w, values in result.items():
        if any(abs(v - data['summary'][w][k]) > 1e-12 for k, v in values.items()):
            raise ValueError('Stored aggregate metric differs')
    return result


def key(candidate):
    m = candidate['metrics']
    return (-candidate['eligible'], -(m['Top1'] + m['MAP@10']) / 2,
            -m['MAP@10'], candidate['weight'], candidate['epoch'])


def select(out):
    cfg = verify_mining(out)['config']
    if (out / 'selection_locked.json').exists():
        raise FileExistsError('Selection already locked')
    dev, train = read(out / 'data/validation.json'), read(out / 'data/train.json')
    summary, hashes, orders, initial, fit = {}, {}, {}, {}, {}
    checked_reports = 0
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            name = f'{arm}_s{seed}'
            trial = out / 'trials' / name
            if read(trial / 'status.json')['stage'] != 'completed':
                raise ValueError('Training is incomplete')
            p = read(trial / 'protocol.json')
            if p['dataset_protocol_sha256'] != sha256_file(out / 'protocol.json') or p['mining_manifest_sha256'] != sha256_file(out / 'mining_manifest.json'):
                raise ValueError('Training protocol differs')
            initial.setdefault(seed, p['initial_adapter_sha256'])
            if initial[seed] != p['initial_adapter_sha256']:
                raise ValueError('Initial adapters differ within a seed')
            summary[name] = {}
            for epoch in range(cfg['epochs'] + 1):
                path = trial / f'validation_epoch{epoch}.json'
                summary[name][epoch] = audit_predictions(dev, read(path), cfg['fusion_weights'])
                hashes[str(path.resolve())] = sha256_file(path)
                checked_reports += len(dev) * len(cfg['fusion_weights'])
                if not epoch:
                    continue
                order_path = trial / f'epoch{epoch}_order.json'
                order = read(order_path)
                orders.setdefault((seed, epoch), order)
                if order != orders[seed, epoch] or len(order) != 312 or len(set(order)) != 312:
                    raise ValueError('Training order or effective batch differs')
                if set(order) != {r['id'] for r in train if r['eligible_for_gold_ranking_loss']}:
                    raise ValueError('Gradient cohort differs')
                hashes[str(order_path.resolve())] = sha256_file(order_path)
                adapter = trial / f'epoch{epoch}/adapter'
                c = read(adapter / 'adapter_config.json')
                if sha256_file(adapter / 'adapter.safetensors') != c['adapter_sha256'] or sha256_file(adapter.parent / 'protocol.json') != c['protocol_sha256']:
                    raise ValueError('Adapter identity differs')
                if c['base_files_sha256'] != p['base_model']['files_sha256']:
                    raise ValueError('Adapter base identity differs')
                for file in (adapter / 'adapter.safetensors', adapter / 'adapter_config.json', adapter.parent / 'protocol.json'):
                    hashes[str(file.resolve())] = sha256_file(file)
            train_file = trial / 'train_final.json'
            fit[name] = audit_predictions(train, read(train_file), cfg['fusion_weights'])['1.0']
            checked_reports += len(train) * len(cfg['fusion_weights'])
            for file in (trial / 'protocol.json', trial / 'summary.json', train_file):
                hashes[str(file.resolve())] = sha256_file(file)
    first = f"{cfg['arms'][0]}_s{cfg['seeds'][0]}"
    baseline = summary[first][0]['0.0']
    base = summary[first][0]['1.0']
    if any(v[0] != summary[first][0] for v in summary.values()):
        raise ValueError('Untrained development baselines differ')
    fixed = {arm: [summary[f'{arm}_s{seed}'][cfg['primary_epoch']][str(cfg['primary_student_weight'])]
                   for seed in cfg['seeds']] for arm in cfg['arms']}
    gate = screening_gate(fixed, cfg)
    grid, chosen, choices = {}, {}, {}
    for arm in cfg['arms']:
        candidates = []
        for epoch in range(1, cfg['epochs'] + 1):
            for weight in cfg['fusion_weights']:
                m = {k: statistics.fmean(summary[f'{arm}_s{seed}'][epoch][str(weight)][k] for seed in cfg['seeds'])
                     for k in ('Top1', 'MAP@10', 'Top10')}
                candidates.append({'epoch': epoch, 'weight': weight, 'metrics': m,
                                   'eligible': all(m[k] >= baseline[k] - 1e-12 for k in ('Top1', 'MAP@10'))})
        grid[arm] = sorted(candidates, key=key)
        chosen[arm] = grid[arm][0]
        for seed in cfg['seeds']:
            name = f'{arm}_s{seed}'
            c = chosen[arm]
            trial = out / 'trials' / name
            path = trial / f"validation_epoch{c['epoch']}.json"
            choices[name] = {'trial': name, 'arm': arm, 'seed': seed, 'epoch': c['epoch'], 'weight': c['weight'],
                'model_size': '4B', 'model_path': cfg['model_path'], 'input_tokens': cfg['input_tokens'],
                'microbatch_tokens': cfg['inference_microbatch_tokens'], 'merged': False,
                'adapter': str((trial / f"epoch{c['epoch']}/adapter").resolve()),
                'validation_file': str(path.resolve()), 'validation_sha256': sha256_file(path),
                'metrics': summary[name][c['epoch']][str(c['weight'])]}
    result = {'choices': choices, 'shared_choices': chosen, 'all_development_candidates': grid,
              'primary_fixed_setting': fixed, 'primary_gate': gate, 'baseline': baseline, 'base_4b': base,
              'train_fit_final': fit, 'recommended_arm_on_development': min(chosen, key=lambda a: key(chosen[a])),
              'seeds': cfg['seeds'], 'dataset_protocol_sha256': sha256_file(out / 'protocol.json'),
              'program_sha256': sha256_file(Path(__file__)), 'locked_at': now(),
              'no_best_seed_selection': True, 'no_new_transfer_outcomes_used': True}
    save(out / 'training_artifact_audit.json', {'status': 'passed', 'files_sha256': hashes,
         'method_report_checks': checked_reports, 'matched_initialization_and_order': True})
    save(out / 'selection_locked.json', result)
    save(out / 'selection_audit.json', {'status': 'passed', 'selection_sha256': sha256_file(out / 'selection_locked.json'),
         'training_artifact_audit_sha256': sha256_file(out / 'training_artifact_audit.json')})
    print('Development gate', gate, flush=True)


def verify_selection(out):
    cfg = verify_mining(out)['config']
    audit = read(out / 'selection_audit.json')
    for name, field in [('selection_locked.json', 'selection_sha256'), ('training_artifact_audit.json', 'training_artifact_audit_sha256')]:
        if sha256_file(out / name) != audit[field]:
            raise ValueError('Selected artifacts changed')
    for name, digest in read(out / 'training_artifact_audit.json')['files_sha256'].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError('Training artifact changed: ' + name)
    return cfg, read(out / 'selection_locked.json')


def report(out):
    cfg, lock = verify_selection(out)
    inputs, labels = read(out / 'test_inputs.json'), read(out / 'test_labels.json')
    train, dev = read(out / 'data/train.json'), read(out / 'data/validation.json')
    repositories = [{r['repository'] for r in rows} for rows in (train, dev, labels)]
    if any(repositories[i] & repositories[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Project overlap')
    norm = lambda s: hashlib.sha256(' '.join(s.casefold().split()).encode()).hexdigest()
    texts = [{norm(r['query']) for r in rows if r['query']} for rows in (train, dev)]
    if texts[0] & texts[1] or (texts[0] | texts[1]) & {r['normalized_body_sha256'] for r in labels}:
        raise ValueError('Report text overlap')
    predictions, hashes = {}, {}
    for name, choice in lock['choices'].items():
        path = out / 'transfer_predictions' / f'{name}.json'
        predictions[name] = read(path)
        p = predictions[name]
        if p['choice'] != choice or p['selection_sha256'] != sha256_file(out / 'selection_locked.json') or p['inputs_sha256'] != sha256_file(out / 'test_inputs.json'):
            raise ValueError('Transfer identity differs')
        if len(p['records']) != 77:
            raise ValueError('Missing transfer predictions')
        adapter = read(Path(choice['adapter']) / 'adapter_config.json')
        if adapter['base_files_sha256'] != p['model_identity']['files_sha256']:
            raise ValueError('Inference model identity differs')
        hashes[str(path.resolve())] = sha256_file(path)
    cases = []
    for index, (row, label) in enumerate(zip(inputs, labels, strict=True)):
        if row['id'] != label['id'] or norm(row['query']) != label['normalized_body_sha256']:
            raise ValueError('Transfer report identity differs')
        case = {k: label[k] for k in ('id', 'repository', 'dataset_row', 'normalized_body_sha256')}
        case['baseline'] = metrics(row['head'] + row['tail'], label['gold'])
        for name, data in predictions.items():
            p = data['records'][index]
            ranking = independent_order(row, p['scores'], data['choice']['weight'])
            if p['id'] != row['id'] or p['ranking'] != ranking or set(ranking[:10]) != set(row['head']) or ranking[10:] != row['tail']:
                raise ValueError('Ranking/candidate/tail invariant broken')
            case[name] = metrics(ranking, label['gold'])
            if any(abs(case[name][k] - p['metrics'][v]) > 1e-12 for k, v in KEYS.items()):
                raise ValueError('Transfer metric differs')
        for arm in cfg['arms']:
            case[arm] = {k: statistics.fmean(case[f'{arm}_s{s}'][k] for s in cfg['seeds']) for k in KEYS}
        cases.append(case)
    methods = ['baseline', *predictions, *cfg['arms']]
    aggregate = lambda rows: {m: {k: statistics.fmean(r[m][k] for r in rows) for k in KEYS} for m in methods}
    summary = aggregate(cases)
    unique = {}
    for row in sorted(cases, key=lambda r: r['dataset_row']):
        unique.setdefault(row['normalized_body_sha256'], row)
    tests = {}
    for control in cfg['gate_controls']:
        tests[control] = {}
        for metric in ('Top1', 'MAP@10'):
            delta = [r['focus_teacher'][metric] - r[control][metric] for r in cases]
            stats = inference(delta, [r['repository'] for r in cases], seed=20261201, repetitions=5000)
            totals = [sum(d for d, r in zip(delta, cases) if r['repository'] == repo) for repo in sorted(repositories[2])]
            null = [sum(s*t for s, t in zip(signs, totals)) / 77 for signs in itertools.product((-1, 1), repeat=3)]
            stats['project_sign_flip_p'] = sum(abs(n) >= abs(statistics.fmean(delta)) - 1e-15 for n in null) / len(null)
            tests[control][metric] = stats
    flat = [v for values in tests.values() for v in values.values()]
    previous = 0.
    for i, stats in enumerate(sorted(flat, key=lambda s: s['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (len(flat)-i)*stats['p_two_sided_paired_randomization']))
        stats['holm_p_six_comparisons'] = previous
    speed = {n: {'mean_seconds': statistics.fmean(r['elapsed_seconds'] for r in d['records']),
                 'median_seconds': statistics.median(r['elapsed_seconds'] for r in d['records'])} for n, d in predictions.items()}
    diagnosis = {m: {k: read(out / 'diagnostics' / m / 'summary.json')[k] for k in ('train', 'validation')}
                 for m in ('base_4b', 'supervised_4b', 'distilled_4b')}
    result = {'reports': 77, 'seeds': cfg['seeds'], 'primary_development_gate': lock['primary_gate'],
              'development_fixed': lock['primary_fixed_setting'], 'shared_choices': lock['shared_choices'],
              'historical77': summary, 'unique76': aggregate(list(unique.values())),
              'per_project': {p: aggregate([r for r in cases if r['repository'] == p]) for p in sorted(repositories[2])},
              'historical_statistics_seed_averaged_per_report': tests, 'speed': speed,
              'original_4b_fit_diagnosis': diagnosis, 'final_train_fit': lock['train_fit_final'],
              'scope': cfg['scope'], 'not_a_new_blind_test': True, 'no_more_trials_scheduled': True}
    save(out / 'final_report.json', result)
    save(out / 'final_paired_cases.json', cases)
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['cohort', 'method', *KEYS])
        writer.writeheader()
        for cohort, values in [('historical77', summary), ('unique76', result['unique76'])]:
            for method, m in values.items():
                writer.writerow({'cohort': cohort, 'method': method, **m})
    lines = ['# 4B训练信号小规模验证', '', '原500条：333训练、167开发，312条进入梯度。四种损失、两个固定种子、各两轮。',
             '四组共享真实标签损失和保护项；困难候选仅从训练集基座分数挑选。未新增教师调用或解释/代码证据标注。', '',
             '## 预先固定的开发集比较（第2轮、学生权重1）', '',
             '| 设置 | 种子1 Top1 | 种子1 MAP | 种子2 Top1 | 种子2 MAP |', '|---|---:|---:|---:|---:|']
    for arm, values in lock['primary_fixed_setting'].items():
        a, b = values
        lines.append(f'| {NAMES[arm]} | {a["Top1"]:.2%} | {a["MAP@10"]:.6f} | {b["Top1"]:.2%} | {b["MAP@10"]:.6f} |')
    lines += ['', '开发筛选结论：' + ('通过，值得在新数据上确认。' if lock['primary_gate']['passed'] else '未通过，按协议停止这套配方的自动扩展。'),
              '该门槛是工程筛选规则，不是统计显著性检验；失败不等于否定所有蒸馏方法。', '',
              '## 冻结共享轮次/融合后，历史77条（两个种子指标的平均，不是模型集成）', '',
              '| 设置 | Top1 | MAP@10 | 轮次 | 学生权重 |', '|---|---:|---:|---:|---:|']
    lines.append(f'| 新ABC | {summary["baseline"]["Top1"]:.2%} | {summary["baseline"]["MAP@10"]:.6f} | — | — |')
    for arm in cfg['arms']:
        c, m = lock['shared_choices'][arm], summary[arm]
        lines.append(f'| {NAMES[arm]} | {m["Top1"]:.2%} | {m["MAP@10"]:.6f} | {c["epoch"]} | {c["weight"]} |')
    lines += ['', '每组两个种子都报告，不挑最好种子。77条已在早前实验观察过；去重76条、分项目和配对检验见final_report.json。',
              '统计以77条报告为单位平均两个种子的差异，没有把它们当成154条独立数据。六项比较作Holm校正。', '',
              '## 原4B训练集拟合诊断（312条有效训练报告）', '',
              '| 模型 | 训练Top1 | 训练MAP | 开发167 Top1 | 开发MAP |', '|---|---:|---:|---:|---:|']
    for name, d in diagnosis.items():
        t = d['train']['eligible_train_loss']['methods']['student_only']
        v = d['validation']['all_reports']['methods']['student_only']
        lines.append(f'| {name} | {t["Top1"]:.2%} | {t["MAP@10"]:.6f} | {v["Top1"]:.2%} | {v["MAP@10"]:.6f} |')
    lines += ['', '教师对应训练/开发表现及新模型训练拟合均在JSON报告中；两轮训练不能证明收敛后的容量上限。',
              '推理仍只读原报告和单文件证据。耗时采用同一GPU单并发预热后的编码/评分/排序，排除模型加载和上游A/B/C。',
              '仅验证排名目标设计；若收益只来自难例加权，不将其归因为学到了教师推理。所有适配器保存在trials/，没有自动部署。']
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    save(out / 'independent_audit.json', {'status': 'passed', 'reports': 77, 'method_report_checks': 77 * len(predictions),
         'selection_sha256': sha256_file(out / 'selection_locked.json'), 'report_sha256': sha256_file(out / 'final_report.json'),
         'prediction_files_sha256': hashes, 'training_checks': read(out / 'training_artifact_audit.json')['method_report_checks'],
         'checks': ['matched seeds/initialization/orders', 'independent dev/train/transfer metrics',
                    'project/text separation', 'unchanged head/tail', 'shared epoch/fusion selection', 'frozen screening gate']})
    save(out / 'status.json', {'stage': 'completed', 'updated_at': now(), 'audit': 'passed',
         'development_gate_passed': lock['primary_gate']['passed'], 'decision': lock['primary_gate']['decision']})
    print('Completed:', lock['primary_gate']['decision'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'evaluate', 'report'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    if args.action == 'select':
        select(args.output.resolve())
    elif args.action == 'evaluate':
        verify_selection(args.output.resolve())
        transfer_evaluate(args.output.resolve(), args.device)
    else:
        report(args.output.resolve())
