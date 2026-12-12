"""Remove only .25u on frozen validation400, retaining .75z, 4p and Max head10."""
import argparse
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis'), str(ROOT / 'scripts/experiments')]
from analyze_max_margin_joint4b import (MODELS, METRICS, checked, digest, fused_order,
                                       metrics, numeric_equal, read, require, save, sha)
from run_reranker_capacity500 import max_order

METHODS = ('Max', 'No_joint', 'C_0.6B', 'C_4B')
DEFAULT = ROOT / 'results/max_margin_distillation/20261203_v1'


def summarize(cases):
    result = {}
    for model in MODELS:
        values = {method: {metric: statistics.mean(c['models'][model]['metrics'][method][metric]
                                                   for c in cases) for metric in METRICS}
                  for method in METHODS}
        contributions = {}
        for method in ('C_0.6B', 'C_4B'):
            corrected = [c['id'] for c in cases if c['models'][model]['metrics'][method]['Top1'] >
                         c['models'][model]['metrics']['No_joint']['Top1']]
            regressed = [c['id'] for c in cases if c['models'][model]['metrics'][method]['Top1'] <
                         c['models'][model]['metrics']['No_joint']['Top1']]
            contributions[method] = {
                'delta': {k: values[method][k] - values['No_joint'][k] for k in METRICS},
                'corrected': len(corrected), 'regressed': len(regressed),
                'net': len(corrected) - len(regressed),
                'corrected_ids': corrected, 'regressed_ids': regressed}
        result[model] = {'methods': values, 'joint_contribution_vs_no_joint': contributions,
                         'top1_hits': {m: sum(c['models'][model]['metrics'][m]['Top1'] for c in cases)
                                       for m in METHODS}}
    result['seed_mean'] = {
        'methods': {method: {metric: statistics.mean(result[m]['methods'][method][metric] for m in MODELS)
                            for metric in METRICS} for method in METHODS},
        'top1_hits': {method: statistics.mean(result[m]['top1_hits'][method] for m in MODELS) for method in METHODS},
        'joint_contribution_vs_no_joint': {
            method: {'delta': {k: statistics.mean(result[m]['joint_contribution_vs_no_joint'][method]['delta'][k]
                                                  for m in MODELS) for k in METRICS},
                     **{k: statistics.mean(result[m]['joint_contribution_vs_no_joint'][method][k] for m in MODELS)
                        for k in ('corrected', 'regressed', 'net')}} for method in ('C_0.6B', 'C_4B')},
        'interpretation': 'Metric arithmetic mean; not an ensemble.'}
    return {'reports': len(cases), 'models': result}


def analyze(out):
    source = out / 'joint4b_validation_20261204'
    dest = out / 'joint_ablation_validation_20261204'
    protocol = read(source / 'protocol.json')
    audit = read(source / 'analysis/independent_audit.json')
    require(audit['status'] == 'passed' and audit['protocol_sha256'] == sha(source / 'protocol.json'),
            'Joint4B source audit/protocol differs')
    for p, checksum in protocol['files_sha256'].items():
        require(sha(p) == checksum, 'Frozen source changed: ' + p)
    rows = checked(out / 'data/validation.json', protocol['rows_sha256'])
    require(len(rows) == 400 and sum(r['hard'] for r in rows) == 70, 'Expected validation400')
    row_map = {r['position']: r for r in rows}
    plan = checked(source / 'plan.json', protocol['plan_sha256'])
    previous = checked(source / 'analysis/per_report.json', audit['output_sha256']['per_report.json'])
    previous_map = {r['position']: r for r in previous}
    previous_summary = checked(source / 'analysis/summary.json', audit['output_sha256']['summary.json'])
    require(len(plan) == 400 and len(previous_map) == 400, 'Incomplete source report inventory')
    cases, ledger = [], {}
    for item in plan:
        row = row_map[item['position']]
        old = previous_map[row['position']]
        require(old['id'] == row['id'] == item['id'], 'Report identity changed')
        joint = checked(old['joint_score_file'], old['joint_score_sha256'])
        ledger[old['joint_score_file']] = old['joint_score_sha256']
        record = {k: row[k] for k in ('id', 'position', 'repository', 'hard', 'gold')}
        record['models'] = {}
        for name in MODELS:
            spec = item['students'][name]
            source_case = checked(spec['case_file'], spec['case_sha256'])
            ledger[spec['case_file']] = spec['case_sha256']
            require(source_case['row_sha256'] == digest(row), 'Student row changed')
            maximum, z = max_order(row['paths'], source_case['chunk_scores'])
            require(maximum == source_case['orders']['Max'] and z == source_case['max_scores'], 'Max changed')
            require(source_case['prior'] == row['prior'], 'Prior changed')
            old_joint = {v['file_path']: v['score'] for v in source_case['joint_scores']}
            teacher_joint = {p: joint['scores'][p]['score'] for p in maximum[:10]}
            orders = {'Max': maximum,
                      'No_joint': sorted(maximum[:10], key=lambda p: -(.75 * z[p] + 4 * row['prior'][p])) + maximum[10:],
                      'C_0.6B': fused_order(maximum, z, old_joint, row['prior']),
                      'C_4B': fused_order(maximum, z, teacher_joint, row['prior'])}
            values = {k: metrics(v, row['gold']) for k, v in orders.items()}
            for method in ('Max', 'C_0.6B', 'C_4B'):
                require(orders[method] == old['models'][name]['orders'][method], 'Existing ranking changed')
                for metric in METRICS:
                    numeric_equal(values[method][metric], old['models'][name]['metrics'][method][metric], method)
            for method in METHODS:
                require(set(orders[method][:10]) == set(maximum[:10]) and orders[method][10:] == maximum[10:],
                        'Head membership or tail changed')
                for metric in ('Top10', 'Recall@10'):
                    require(values[method][metric] == values['Max'][metric], 'Fixed-head membership metric changed')
            record['models'][name] = {'orders': orders, 'metrics': values}
        cases.append(record)
    summary = {**summarize(cases), 'status': 'completed', 'created_unix': time.time(),
               'groups': {key: summarize([c for c in cases if bool(c['hard']) == flag])
                          for key, flag in [('hard', True), ('ordinary', False)]},
               'formulas': {'Max': 'z', 'No_joint': '.75z+4p', 'C_0.6B': '.75z+.25u_0.6B+4p',
                            'C_4B': '.75z+.25u_4B+4p'},
               'scope': 'Same development400 and two locked Max students; delete only joint term, no weight '
                        'renormalization, coefficient tuning, retraining, test reading or model inference.'}
    for name in (*MODELS, 'seed_mean'):
        for method in ('Max', 'C_0.6B', 'C_4B'):
            for metric in METRICS:
                numeric_equal(summary['models'][name]['methods'][method][metric],
                              previous_summary['models'][name]['methods'][method][metric], 'Source mean')
    lines = ['# 固定蒸馏Max：开发400去除联合项', '',
             '两个已选学生的Max、前十候选、先验和尾部保持不变。新增对照为0.75z+4p，仅移除0.25u，'
             '不重新归一化系数。全部结果为同一400条开发报告，两个种子的指标算术平均。', '',
             '| 设置 | Top1 | Top10 | MAP@10 |', '|---|---:|---:|---:|']
    for method in ('C_0.6B', 'C_4B', 'No_joint', 'Max'):
        m = summary['models']['seed_mean']['methods'][method]
        lines.append(f"| {method}：{summary['formulas'][method]} | {m['Top1']:.3%} | {m['Top10']:.2%} | {m['MAP@10']:.6f} |")
    lines += ['', '| 联合项相对无联合项的贡献 | ΔTop1（百分点） | ΔMAP@10 | 平均净增命中 |',
              '|---|---:|---:|---:|']
    for method, v in summary['models']['seed_mean']['joint_contribution_vs_no_joint'].items():
        lines.append(f"| {method} | {100*v['delta']['Top1']:+.3f} | {v['delta']['MAP@10']:+.6f} | {v['net']:+g} |")
    lines += ['', '| 种子 | 无联合Top1 | 无联合MAP@10 | 原联合纠正/退化 | 4B联合纠正/退化 |',
              '|---|---:|---:|---:|---:|']
    for name in MODELS:
        m = summary['models'][name]
        a, b = [m['joint_contribution_vs_no_joint'][k] for k in ('C_0.6B', 'C_4B')]
        lines.append(f"| {name} | {m['methods']['No_joint']['Top1']:.2%} | {m['methods']['No_joint']['MAP@10']:.6f} | "
                     f"{a['corrected']}/{a['regressed']} | {b['corrected']}/{b['regressed']} |")
    lines += ['', '纠正/退化均以无联合项为对照。Top10和Recall@10保持不变；MAP以全部金标文件数为分母。'
              '纯Max额外展示用于区分先验和联合项，不能将其等同于0.75z+4p。', '',
              '当前0.6B联合项贡献较小（Top1净增0.75个百分点），4B联合项相对无联合仍贡献3.25个百分点。'
              '若暂缓联合蒸馏，应理解为实验优先级取舍，不能据此认定联合信息无用；学生能否学到教师收益尚未验证。', '']
    save(dest / 'summary.json', summary)
    save(dest / 'per_report.json', cases)
    (dest / 'report.md').write_text('\n'.join(lines))
    sources = [Path(__file__), source / 'protocol.json', source / 'plan.json', source / 'analysis/independent_audit.json',
               source / 'analysis/per_report.json', source / 'analysis/summary.json', out / 'data/validation.json',
               out / 'selection_locked.json', ROOT / 'scripts/analysis/analyze_max_margin_joint4b.py',
               ROOT / 'scripts/experiments/run_reranker_capacity500.py']
    save(dest / 'audit.json', {'status': 'passed', 'reports': 400, 'model_reports': 800,
         'unchanged_head_tail_checks': 3200, 'unchanged_top10_recall_checks': 6400,
         'source_files_sha256': {str(p.resolve()): sha(p) for p in sources},
         'score_source_inventory_sha256': digest(ledger),
         'output_sha256': {n: sha(dest / n) for n in ('summary.json', 'per_report.json', 'report.md')}})
    print((dest / 'report.md').read_text())
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    analyze(args.output.resolve())
