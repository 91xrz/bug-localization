"""Independently rebuild the locked joint-adapter test comparison."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from evaluate_joint_margin_distillation import (DEFAULT, METRICS, checked, digest, load_row,
    packet_hash, read, require, save, seed_number, sha256_file, validate_test_selection)


def independent_metrics(order, gold):
    gold = set(gold)
    require(gold and len(order) == len(set(order)), 'Invalid gold or duplicate ranking')
    hits = [i for i, path in enumerate(order[:10], 1) if path in gold]
    return {'Top1': int(1 in hits), 'Top5': int(any(r <= 5 for r in hits)), 'Top10': int(bool(hits)),
            'MAP@10': sum(n / r for n, r in enumerate(hits, 1)) / len(gold),
            'MRR@10': 1. / hits[0] if hits else 0., 'Recall@10': len(hits) / len(gold)}


def independent_order(row, scores):
    require(set(scores) == set(row['max_order'][:10]) and row['head'] == row['max_order'][:10],
            'New joint score inventory differs from fixed head')
    require(all(math.isfinite(v) for v in scores.values()), 'Nonfinite joint score')
    ranked = [(path, .75 * row['max_scores'][path] + .25 * scores[path] + 4 * row['prior'][path])
              for path in row['head']]
    ranked.sort(key=lambda pair: -pair[1])
    return [path for path, _ in ranked] + row['max_order'][10:]


def assert_numbers(actual, expected, context):
    require(actual.keys() == expected.keys(), 'Metric fields differ: ' + context)
    for key in expected:
        require(isinstance(actual[key], (int, float)) and math.isfinite(actual[key])
                and abs(actual[key] - expected[key]) < 1e-12, 'Metric differs: ' + context + '/' + key)


def summarize_seed(cases):
    n = len(cases)
    methods = {stage: {metric: statistics.mean(c['metrics'][stage][metric] for c in cases) if n else None
                       for metric in METRICS} for stage in ('Max', 'C')}
    baseline = {stage: {metric: statistics.mean(c['baseline_metrics'][stage][metric] for c in cases) if n else None
                        for metric in METRICS} for stage in ('Max', 'C')}
    corrected = [c['id'] for c in cases if c['metrics']['C']['Top1'] > c['baseline_metrics']['C']['Top1']]
    regressed = [c['id'] for c in cases if c['metrics']['C']['Top1'] < c['baseline_metrics']['C']['Top1']]
    return {'reports': n, 'successful': sum(c['status'] == 'ok' for c in cases),
            'methods': methods, 'baseline_methods': baseline,
            'delta': {m: methods['C'][m] - baseline['C'][m] if n else None for m in METRICS},
            'top1_hits': {k: sum(c['metrics'][k]['Top1'] for c in cases) for k in methods},
            'baseline_top1_hits': {k: sum(c['baseline_metrics'][k]['Top1'] for c in cases) for k in methods},
            'paired_Top1': {'corrected': len(corrected), 'regressed': len(regressed),
                             'net': len(corrected) - len(regressed),
                             'corrected_ids': corrected, 'regressed_ids': regressed}}


def summarize_cases(cases, seeds=(20261203, 20261204)):
    """Average report metrics within each seed, then average the two seeds."""
    names = [f'seed{seed_number(seed)}' for seed in seeds]
    require(len(names) == 2 and len(set(names)) == 2, 'Two distinct selected seeds required')
    models = {name: summarize_seed([{**c['models'][name], 'id': c['id'], 'status': c['status']} for c in cases])
              for name in names}
    n = len(cases)
    mean = {field: {stage: {m: statistics.mean(models[name][field][stage][m] for name in names) if n else None
                            for m in METRICS} for stage in ('Max', 'C')}
            for field in ('methods', 'baseline_methods')}
    mean.update(delta={m: statistics.mean(models[name]['delta'][m] for name in names) if n else None for m in METRICS},
                top1_hits={stage: statistics.mean(models[name]['top1_hits'][stage] for name in names)
                           for stage in ('Max', 'C')},
                baseline_top1_hits={stage: statistics.mean(models[name]['baseline_top1_hits'][stage] for name in names)
                                    for stage in ('Max', 'C')},
                paired_Top1={k + '_mean': statistics.mean(models[name]['paired_Top1'][k] for name in names)
                             for k in ('corrected', 'regressed', 'net')},
                interpretation='Arithmetic mean of two seeds, not an ensemble.')
    models['seed_mean'] = mean
    return {'reports': n, 'successful': sum(c['status'] == 'ok' for c in cases), 'models': models}


def audit_evaluation(case, row, manifest_digest, inp, packets):
    require(case['row_sha256'] == digest(row) and case['manifest_sha256'] == manifest_digest,
            'Test case row or manifest identity differs')
    for key in ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status', 'gold',
                'input_sha256', 'fixed_max_seed', 'fixed_max_student_sha256', 'max_scores', 'prior', 'max_hard'):
        require(case[key] == row[key], 'Test case identity differs: ' + key)
    require(case.get('joint_hard') is None, 'Test may not be grouped by joint-teacher correctness')
    scores = {v['file_path']: v for v in case['joint_scores']}
    require(len(scores) == len(case['joint_scores']), 'Duplicate joint score')
    for path, value in scores.items():
        require(value['packet_sha256'] == packet_hash(inp['query'], packets[path]), 'Joint packet hash differs')
        require(isinstance(value['input_tokens'], int) and 0 < value['input_tokens'] <= 4096
                and math.isfinite(value['score']) and 0 <= value['probability'] <= 1, 'Invalid joint output')
    new_order = independent_order(row, {p: v['score'] for p, v in scores.items()})
    baseline_order = independent_order(row, row['baseline_joint_scores'])
    require(baseline_order == row['baseline_final_order'], 'Current baseline fusion changed')
    orders = {'Max': row['max_order'], 'C': new_order}
    baseline_orders = {'Max': row['max_order'], 'C': baseline_order}
    require(case['orders'] == orders and case['baseline_orders'] == baseline_orders, 'Stored test ordering differs')
    result = {'orders': orders, 'baseline_orders': baseline_orders,
              'metrics': {k: independent_metrics(v, row['gold']) for k, v in orders.items()},
              'baseline_metrics': {k: independent_metrics(v, row['gold']) for k, v in baseline_orders.items()}}
    for field in ('metrics', 'baseline_metrics'):
        for stage in ('Max', 'C'):
            assert_numbers(case[field][stage], result[field][stage], field + '/' + stage)
    for metric in ('Top10', 'Recall@10'):
        require(result['metrics']['C'][metric] == result['metrics']['Max'][metric]
                == result['baseline_metrics']['C'][metric], 'Fixed head membership metric changed')
    return result


def report_text(summary):
    selection = summary['selection']
    best = selection['best_student']
    lines = ['# 固定Max后的联合分差蒸馏：1294条测试报告', '',
             '主基线为每个种子已经选定的蒸馏Max加原始0.6B联合分；只替换联合评分模型。'
             '文件Max、前十候选、先验、尾部和0.75z+0.25u+4p公式固定。', '',
             f"开发锁定的最佳训练设置：学习率{best['learning_rate']:.0e}，第{best['epoch']}轮，"
             f"两种子平均开发Top1={best['mean_C_Top1']:.3%}。"
             + ('开发推荐保留原始联合基座epoch0；仍报告已锁定最佳训练设置的测试结果。'
                if selection['selected']['kind'] == 'base' else '开发推荐采用该联合蒸馏设置。'), '',
             '| 种子 | Max Top1 | 当前基线C Top1 | 联合蒸馏C Top1 | ΔTop1 | 基线MAP@10 | 新MAP@10 | 原Top10 | 新Top10 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, result in summary['models'].items():
        base, current = result['baseline_methods']['C'], result['methods']['C']
        lines.append(f"| {name} | {result['methods']['Max']['Top1']:.2%} | {base['Top1']:.2%} | "
                     f"{current['Top1']:.2%} | {result['delta']['Top1'] * 100:+.3f}个百分点 | "
                     f"{base['MAP@10']:.6f} | {current['MAP@10']:.6f} | {base['Top10']:.2%} | {current['Top10']:.2%} |")
    target = summary['target']
    lines += ['', f"相对当前基线的预设目标为Top1增加{target['absolute_percentage_points']:.1f}个百分点；"
              f"两种子平均变化{summary['models']['seed_mean']['delta']['Top1'] * 100:+.3f}个百分点，"
              + ('达到目标。' if target['achieved'] else '未达到目标。'), '',
              '| 种子 | 纠正 | 破坏 | 净增 |', '|---|---:|---:|---:|']
    for name, result in summary['models'].items():
        if name == 'seed_mean':
            continue
        paired = result['paired_Top1']
        lines.append(f"| {name} | {paired['corrected']} | {paired['regressed']} | {paired['net']:+d} |")
    lines += ['', '两种子结果及指标算术平均均报告，不选择测试表现更好的种子，也不组成集成。'
              '每个种子的全部1294报告计入分母，原上游失败报告保留并计零。'
              'AP@10分母为全部金标文件；Top10和Recall@10按报告核验不变。', '',
              '该语料和原有划分已被观察，测试模型在开发集选定并锁定后才评价；'
              '本轮不使用测试联合教师正确性来定义子集或选择模型。', '']
    return '\n'.join(lines)


def analyze(output):
    output = Path(output).resolve()
    protocol = read(output / 'protocol.json')
    for path, checksum in protocol['files_sha256'].items():
        require(sha256_file(Path(path)) == checksum, 'Frozen protocol dependency changed: ' + path)
    selection_path = output / 'selection_locked.json'
    selection = read(selection_path)
    require(selection['protocol_sha256'] == sha256_file(output / 'protocol.json'), 'Selection protocol differs')
    selected = {seed_number(m['seed']): m for m in selection['models']}
    seeds = tuple(protocol['config']['seeds'])
    require(len(seeds) == 2 and set(selected) == set(seeds), 'Selected seeds differ from protocol')
    all_cases, artifacts, manifest_checks = {}, {}, []
    for seed in seeds:
        model = selected[seed]
        rows_file = output / 'data' / f'seed{seed}' / 'test.json'
        rows = read(rows_file)
        require(len(rows) == 1294 and len({r['id'] for r in rows}) == 1294
                and len({r['position'] for r in rows}) == 1294, 'Incomplete test denominator')
        require([r['position'] for r in rows if r['status'] != 'ok'] == [1274], 'Original failure must remain in test')
        validate_test_selection(output, model['adapter_path'], seed, rows)
        folder = output / 'evaluations' / f'test_seed{seed}'
        manifest = read(folder / 'manifest.json')
        manifest_digest = digest(manifest)
        require(manifest['seed'] == seed and manifest['split'] == 'test'
                and manifest['rows_sha256'] == digest(rows)
                and manifest['protocol_sha256'] == sha256_file(output / 'protocol.json')
                and manifest['selection_sha256'] == sha256_file(selection_path)
                and manifest['fixed_max_student_sha256'] == model['fixed_max_student_sha256']
                and manifest['fixed_max_source_selection_sha256'] == model['fixed_max_source_selection_sha256']
                and manifest['adapter_sha256'] == model['adapter_sha256'], 'Test manifest identity differs')
        require(manifest['formula'] == '.75z+.25u+4p' and manifest['head'] == 10
                and manifest['joint_max_tokens'] == 4096, 'Evaluation score protocol differs')
        if model.get('joint_student_sha256'):
            require(manifest['student_sha256'] == model['joint_student_sha256'], 'Test joint model fingerprint differs')
        started = read(folder / 'started.json')
        require(started['manifest_sha256'] == manifest_digest
                and started['started_unix'] >= selection['locked_unix'], 'Test started before selection was locked')
        require(len(list((folder / 'cases').glob('*.json'))) == len(rows), 'Extra or missing test cases')
        model_cases = []
        for row in rows:
            inp, packets = load_row(row, seed)
            case_file = folder / 'cases' / f"{row['position']:04d}.json"
            checksum = case_file.with_suffix('.sha256').read_text().strip()
            case = checked(case_file, checksum)
            result = audit_evaluation(case, row, manifest_digest, inp, packets)
            identity = {k: row[k] for k in ('id', 'position', 'repository', 'status', 'gold', 'max_hard', 'input_sha256')}
            if row['id'] in all_cases:
                require(all(all_cases[row['id']][k] == v for k, v in identity.items()), 'Seeds evaluated different reports')
            else:
                all_cases[row['id']] = {**identity, 'models': {}}
            all_cases[row['id']]['models'][f'seed{seed}'] = result
            model_cases.append({**case, **result})
            artifacts[str(case_file)] = checksum
        rebuilt = summarize_seed(model_cases)
        stored = read(folder / 'summary.json')
        require(stored['reports'] == 1294 and stored['successful'] == 1293
                and stored['paired_Top1'] == rebuilt['paired_Top1'], 'Test summary counts or paired changes differ')
        for field in ('methods', 'baseline_methods'):
            for stage in ('Max', 'C'):
                assert_numbers(stored[field][stage], rebuilt[field][stage], field + '/' + stage)
        assert_numbers(stored['delta'], rebuilt['delta'], 'delta')
        manifest_checks.append(manifest)
        for path in (rows_file, folder / 'manifest.json', folder / 'summary.json', folder / 'started.json'):
            artifacts[str(path)] = sha256_file(path)
    cases = sorted(all_cases.values(), key=lambda c: c['position'])
    require(len(cases) == 1294 and all(len(c['models']) == 2 for c in cases), 'Paired test coverage differs')
    for field in ('config_sha256', 'evaluator_sha256', 'scorer_sha256', 'formula', 'head', 'joint_max_tokens'):
        require(len({m[field] for m in manifest_checks}) == 1, 'Two seeds used different evaluator rules: ' + field)
    summary = {**summarize_cases(cases, seeds), 'status': 'completed', 'selection': selection,
               'baseline': 'Each selected fixed Max seed plus its cached original0.6B joint scores.',
               'groups': {name: summarize_cases([c for c in cases if bool(c['max_hard']) == hard], seeds)
                          for name, hard in (('old_max_hard', True), ('old_max_ordinary', False))},
               'per_project': {project: summarize_cases([c for c in cases if c['repository'] == project], seeds)
                               for project in sorted({c['repository'] for c in cases})}}
    delta = summary['models']['seed_mean']['delta']['Top1']
    target_gain = protocol['config']['target_top1_gain']
    summary['target'] = {'absolute_percentage_points': target_gain * 100, 'baseline': 'current_fixed_Max_plus_original_joint',
                         'achieved': delta + 1e-12 >= target_gain,
                         'per_seed_achieved': {f'seed{s}': summary['models'][f'seed{s}']['delta']['Top1'] + 1e-12 >= target_gain
                                               for s in seeds}}
    audit = {'status': 'passed', 'checked_unix': time.time(), 'reports': len(cases), 'model_reports': len(cases) * 2,
             'upstream_failures_per_seed': 1, 'baseline': summary['baseline'],
             'selection_sha256': sha256_file(selection_path), 'protocol_sha256': sha256_file(output / 'protocol.json'),
             'all_test_starts_after_lock': True, 'fixed_head_tail_and_membership_metrics_unchanged': True,
             'source_and_prediction_checksums': artifacts, 'manifest_count': len(manifest_checks)}
    destination = output / 'analysis'
    save(destination / 'summary.json', summary)
    save(destination / 'final_report.json', summary)
    save(destination / 'per_report.json', cases)
    (destination / 'report.md').write_text(report_text(summary))
    audit['analyzer_sha256'] = sha256_file(Path(__file__))
    audit['output_sha256'] = {name: sha256_file(destination / name) for name in
                             ('summary.json', 'final_report.json', 'per_report.json', 'report.md')}
    save(destination / 'independent_audit.json', audit)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = analyze(args.output)
    print(result['models']['seed_mean']['delta'], flush=True)


if __name__ == '__main__':
    main()
