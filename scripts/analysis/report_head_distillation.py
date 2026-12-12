"""Independently audit frozen head rankings and report final77 accuracy and speed."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.paired_statistics import inference

OUT = ROOT / 'results/head_distillation/20261128_v1'
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def manual_metrics(order, gold):
    gold = set(gold)
    hits = [i for i, p in enumerate(order[:10], 1) if p in gold]
    return dict(zip(METRICS, [sum(i / r for i, r in enumerate(hits, 1)) / len(gold),
                1 / hits[0] if hits else 0., int(1 in hits), int(any(r <= 5 for r in hits)),
                int(bool(hits)), len(hits) / len(gold)]))


def fused_order(row, scores, weight):
    if not row['upstream_ok']:
        return []
    paths, base = row['head'], row['baseline_scores']
    assert len(scores) == len(paths) and all(math.isfinite(s) for s in scores)
    if weight == 0:
        return paths + row['tail']
    def norm(values):
        lower, upper = min(values), max(values)
        return [0. if upper == lower else (v-lower)/(upper-lower) for v in values]
    a, b = norm(base), norm(scores)
    final = [(1-weight)*x + weight*y for x, y in zip(a, b)]
    return [paths[i] for i in sorted(range(len(paths)), key=lambda i: (-final[i], i))] + row['tail']


def main(out):
    lock = read(out / 'selection_locked.json')
    assert sha(out / 'accuracy_selection.json') == lock['accuracy_selection_sha256']
    assert sha(out / 'test_analysis_plan.json') == lock['test_analysis_plan_sha256']
    assert sha(out / 'protocol.json') == lock['dataset_protocol_sha256']
    dataset_protocol = read(out / 'protocol.json')
    for path, checksum in dataset_protocol['files_sha256'].items():
        assert sha(Path(path)) == checksum, path
    source = read(out / 'test_source_protocol.json')
    labels = read(out / 'test_labels.json')
    assert sha(out / 'test_labels.json') == source['labels_sha256']
    inputs = read(out / 'test_inputs.json')
    baseline_verification = read(out / 'test_baseline_verification.json')
    assert sha(out / 'test_inputs.json') == baseline_verification['inputs_sha256']
    assert len(inputs) == len(labels) == 77
    assert [r['id'] for r in inputs] == [r['id'] for r in labels]
    train = read(out / 'data/train.json')
    development = read(out / 'data/validation.json')
    projects = [{r['repository'] for r in data} for data in (train, development, labels)]
    assert not projects[0] & projects[1] and not projects[0] & projects[2] and not projects[1] & projects[2]
    text_hash = lambda s: hashlib.sha256(' '.join(s.casefold().split()).encode()).hexdigest()
    hashes_train = {text_hash(r['query']) for r in train if r['upstream_ok']}
    hashes_dev = {text_hash(r['query']) for r in development if r['upstream_ok']}
    hashes_test = {r['normalized_body_sha256'] for r in labels}
    assert not hashes_train & hashes_dev and not (hashes_train | hashes_dev) & hashes_test
    source_index = {r['position']: r for r in read(out / 'test_source_index.json')}
    teacher = read(out / 'test_teacher/predictions.json')
    assert read(out / 'test_teacher/status.json')['stage'] == 'completed'
    teacher_protocol = read(out / 'test_teacher/protocol.json')
    assert teacher_protocol['selection_sha256'] == sha(out / 'selection_locked.json')
    assert teacher_protocol['inputs_sha256'] == sha(out / 'test_inputs.json')
    assert teacher_protocol['physical_gpu'] == lock['benchmark_device']['physical_gpu']
    predictions = {name: read(out / 'test_predictions' / (name + '.json'))
                   for name in ('student', 'supervised', 'untrained_packet_control', 'best_distillation')}
    for name, result in predictions.items():
        assert result['selection_sha256'] == sha(out / 'selection_locked.json')
        assert result['test_inputs_sha256'] == sha(out / 'test_inputs.json')
        assert result['physical_device'] == 'cuda:' + str(lock['benchmark_device']['physical_gpu'])
        assert len(result['reports']) == 77
        if result['selection']['adapter']:
            adapter = Path(result['selection']['adapter'])
            config = read(adapter / 'adapter_config.json')
            assert sha(adapter / 'adapter.safetensors') == config['adapter_sha256']
            assert sha(adapter.parent / 'protocol.json') == config['protocol_sha256']
    rows = []
    hash_checks = calls = 0
    for i, (row, lab, teach) in enumerate(zip(inputs, labels, teacher, strict=True)):
        assert row['id'] == teach['id'] == lab['id']
        index = source_index[row['position']]
        raw_path = out / index['file']
        assert sha(raw_path) == index['sha256']
        raw = read(raw_path)
        assert row['query'] == raw['query'] and text_hash(row['query']) == lab['normalized_body_sha256']
        for path, checksum in raw['source_hashes'].items():
            assert sha(Path(path)) == checksum
            hash_checks += 1
        if row['upstream_ok']:
            assert row['prior'] == raw['prior']
            best = {}
            for c in row['scored_chunks']:
                best[c['file_path']] = max(best.get(c['file_path'], -float('inf')), c['score'])
            assert best == row['max_scores']
            max_order = sorted(raw['ab_order'], key=lambda p: (-best[p], raw['ab_order'].index(p)))
            assert max_order == row['max_order']
            values = {p: .75*best[p] + .25*row['joint_scores'][p]['score'] + 4*row['prior'][p] for p in max_order[:10]}
            head = sorted(max_order[:10], key=lambda p: (-values[p], max_order.index(p)))
            assert head == row['head'] and max_order[10:] == row['tail']
            assert [values[p] for p in head] == row['baseline_scores']
        case = out / 'test_teacher/cases' / f"{row['position']:04d}"
        for index_call, path in enumerate(sorted(case.glob('call_*.json'))):
            call = read(path)
            contents = '\n\n'.join('FILE ' + p + '\n' + '\n\n'.join(c['text'] for c in row['evidence'][p]) for p in sorted(row['head']))
            wanted = 'BUG REPORT:\n' + row['query'] + '\n\nCANDIDATE EVIDENCE:\n' + contents
            if index_call:
                wanted += '\nPrevious output repeated or omitted a file. Return each path exactly once: ' + json.dumps(sorted(row['head']))
            assert call['request']['messages'] == [{'role': 'system', 'content': teacher_protocol['prompt']}, {'role': 'user', 'content': wanted}]
            calls += 1
        if teach['status'] == 'ok':
            assert set(teach['ranking'][:10]) == set(row['head']) and len(set(teach['ranking'][:10])) == len(row['head'])
            assert teach['ranking'][10:] == row['tail']
            response = json.loads(read(sorted(case.glob('call_*.json'))[-1])['response'])
            assert response['ranked_files'] == teach['ranking'][:10]
        else:
            assert not teach['ranking']
        item = {**{k: lab[k] for k in ('id', 'repository', 'dataset_row', 'normalized_body_sha256')},
                'baseline': manual_metrics(row['head'] + row['tail'], lab['gold']),
                'teacher': manual_metrics(teach['ranking'], lab['gold'])}
        for name, result in predictions.items():
            pred = result['reports'][i]
            assert pred['id'] == row['id']
            assert pred['ranking'] == fused_order(row, pred['scores'], result['selection']['weight'])
            item[name] = manual_metrics(pred['ranking'], lab['gold'])
            assert abs(item[name]['MAP@10'] - pred['metrics']['average_precision_at_k']) < 1e-12
            assert item[name]['Top1'] == pred['metrics']['top_1']
            assert item[name]['Top10'] == item['baseline']['Top10']
        rows.append(item)
    methods = ('baseline', 'untrained_packet_control', 'supervised', 'best_distillation', 'student', 'teacher')
    def summary(subset):
        return {m: {k: statistics.fmean(r[m][k] for r in subset) for k in METRICS} for m in methods}
    summary_all = summary(rows)
    primary = {}
    for key in ('MAP@10', 'Top1'):
        diff = [r['student'][key] - r['baseline'][key] for r in rows]
        primary[key] = inference(diff, [r['repository'] for r in rows], seed=20261128, repetitions=5000)
        grouped = [sum(d for d, r in zip(diff, rows) if r['repository'] == p) for p in sorted({r['repository'] for r in rows})]
        null = [sum(s*d for s, d in zip(signs, grouped))/len(rows) for signs in itertools.product((-1, 1), repeat=len(grouped))]
        primary[key]['project_sign_flip_p'] = sum(abs(v) >= abs(statistics.fmean(diff))-1e-15 for v in null)/len(null)
    previous = 0.
    for rank, value in enumerate(sorted(primary.values(), key=lambda v: v['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (2-rank)*value['p_two_sided_paired_randomization']))
        value['holm_p_two_primary_metrics'] = previous
    representatives = {}
    for row in sorted(rows, key=lambda r: r['dataset_row']):
        representatives.setdefault(row['normalized_body_sha256'], row)
    unique = list(representatives.values())
    teacher_seconds = sum(r['elapsed_seconds'] for r in teacher)
    student_seconds = predictions['student']['total_seconds']
    common = baseline_verification['baseline_seconds']
    speed = {'reports': 77, 'physical_gpu': lock['benchmark_device']['physical_gpu'], 'concurrency': 1,
             'student_head_seconds': student_seconds, 'teacher_head_seconds': teacher_seconds,
             'head_speedup': teacher_seconds/student_seconds,
             'student_mean_seconds': student_seconds/77, 'teacher_mean_seconds': teacher_seconds/77,
             'student_median_seconds': statistics.median(r['elapsed_seconds'] for r in predictions['student']['reports']),
             'teacher_median_seconds': statistics.median(r['elapsed_seconds'] for r in teacher),
             'common_C_seconds': common, 'C_plus_student_seconds': common + student_seconds,
             'C_plus_teacher_seconds': common + teacher_seconds,
             'C_pipeline_speedup': (common + teacher_seconds)/(common + student_seconds),
             'scope': 'Same reports and physical GPU, concurrency1. Warm model; encoding/scoring/order included. AB generation/retrieval and model load excluded. C_pipeline is sum of separately measured commonC and head stages, not an end-to-end wall benchmark.'}
    report = {'reports': 77, 'unique_report_bodies': len(unique), 'summary': summary_all,
              'primary_statistics': primary, 'deduplicated76': summary(unique),
              'per_project': {p: summary([r for r in rows if r['repository'] == p]) for p in sorted({r['repository'] for r in rows})},
              'student_top1_corrected': sum(r['student']['Top1'] > r['baseline']['Top1'] for r in rows),
              'student_top1_broken': sum(r['student']['Top1'] < r['baseline']['Top1'] for r in rows),
              'teacher_failures': dict(Counter(r.get('error') for r in teacher if r['status'] != 'ok')),
              'speed': speed, 'selection': lock['selected']}
    save(out / 'final_paired_cases.json', rows)
    save(out / 'final_report.json', report)
    save(out / 'speed.json', speed)
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['cohort', 'method', *METRICS])
        writer.writeheader()
        for cohort, scores in [('all77', summary_all), ('deduplicated76', report['deduplicated76']), *report['per_project'].items()]:
            for method, metrics in scores.items():
                writer.writerow({'cohort': cohort, 'method': method, **metrics})
    verified = {'status': 'passed', 'reports': 77, 'source_hash_checks': hash_checks, 'teacher_calls': calls,
                'method_report_checks': len(rows)*len(methods), 'program_sha256': sha(Path(__file__)),
                'selection_sha256': sha(out / 'selection_locked.json'), 'report_sha256': sha(out / 'final_report.json'),
                'checks': ['project and normalized-text split', 'frozen selection and source files', 'independent Max/ABC formula',
                           'actual teacher request and output permutation', 'independent student score fusion',
                           'manual AP/MRR/hit/recall', 'unchanged student head membership/tail', 'all77 and deduplicated76 denominators']}
    save(out / 'independent_audit.json', verified)
    names = {'baseline': '新ABC基线', 'untrained_packet_control': '未训练文件模型＋基线', 'supervised': '仅标签训练＋基线',
             'best_distillation': '开发选定蒸馏模型＋基线', 'student': '最终选定小模型＋基线', 'teacher': '新ABC＋8B'}
    lines = ['# 头部蒸馏：最终77条项目留出结果', '',
             '训练333条、开发167条、最终77条来自另3项目。最终集未参与本轮选择，但有历史基线评测，不称为从未观察的盲测。', '',
             '| 方法 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |', '|---|---:|---:|---:|---:|---:|']
    for name in methods:
        m = summary_all[name]
        lines.append(f'| {names[name]} | {m["MAP@10"]:.6f} | {m["MRR@10"]:.6f} | {m["Top1"]:.2%} | {m["Top5"]:.2%} | {m["Top10"]:.2%} |')
    lines += ['', f'学生首位纠正{report["student_top1_corrected"]}条、破坏{report["student_top1_broken"]}条。', '']
    for key, value in primary.items():
        lo, hi = value['ci95_project_stratified_bootstrap']
        lines += [f'{key}：Δ={value["delta"]:+.6f}，项目内配对95%区间[{lo:+.6f},{hi:+.6f}]；'
                  f'两项主指标Holm p={value["holm_p_two_primary_metrics"]:.6f}，项目整体符号置换p={value["project_sign_flip_p"]:.6f}。', '']
    lines += ['仅3个测试项目，项目级统计分辨率很低，不能据此证明广泛跨项目泛化。', '',
              f'新增头部阶段：学生{student_seconds:.2f}秒、8B教师{teacher_seconds:.2f}秒，提速{speed["head_speedup"]:.2f}倍；'
              f'每报告平均分别{student_seconds/77:.3f}秒和{teacher_seconds/77:.3f}秒。', '',
              f'共同C阶段{common:.2f}秒；按阶段耗时相加，C＋学生与C＋8B分别{common+student_seconds:.2f}秒、'
              f'{common+teacher_seconds:.2f}秒，约{speed["C_pipeline_speedup"]:.2f}倍。此为分阶段估计，未包含AB召回/生成或模型加载。', '',
              f'最终选择的训练目标为{lock["selected"]["arm"]}。所选小模型只替代8B头部重排，融合仍使用新ABC分数；未宣称把整个C与8B压成单次评分。学生与教师使用相同原报告/候选来源，输入预算不同。', '',
              f'8B失败：{report["teacher_failures"]}。学生保持前十集合，Top10应与新ABC相同。', '',
              f'一对Requests报告正文重复；去重76条的基线/学生MAP分别{report["deduplicated76"]["baseline"]["MAP@10"]:.6f}/'
              f'{report["deduplicated76"]["student"]["MAP@10"]:.6f}，Top1分别{report["deduplicated76"]["baseline"]["Top1"]:.2%}/'
              f'{report["deduplicated76"]["student"]["Top1"]:.2%}。', '',
              '配置、全部开发尝试与冻结选择分别见protocol.json、development_comparison.json、accuracy_selection.json和selection_locked.json。独立核验见independent_audit.json。']
    (out / 'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'summary': summary_all, 'speed': speed, 'verification': verified}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    main(parser.parse_args().output.resolve())
