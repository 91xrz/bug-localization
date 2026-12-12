"""Independent, fixed-epoch evaluation of the pointwise teacher pilot."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'
SOURCE = ROOT / 'results/astra_reranking/20261128_teacher500_v1/distillation_dataset/data'
ARMS = ('gold_control', 'joint_teacher', 'pointwise_teacher')
KEYS = {'Top1': 'top_1', 'MAP@10': 'average_precision_at_k', 'Top10': 'top_10'}
SEED = 20261201


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open() as stream:
        return json.load(stream)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def indexed(rows):
    data = {row['id']: row for row in rows}
    check(len(data) == len(rows), 'Duplicate report id')
    return data


def load_data(out):
    data = {s: indexed(read(out / 'data' / (s + '.json'))) for s in ('train', 'teacher_validation', 'validation')}
    check([len(data[s]) for s in ('train', 'teacher_validation', 'validation')] == [50, 30, 167], 'Wrong cohort sizes')
    same_fields = ('position', 'repository', 'head', 'tail', 'gold', 'query', 'documents', 'teacher_ranks',
                   'upstream_ok', 'teacher_ok', 'baseline_scores')
    for s in ('train', 'validation'):
        source = indexed(read(SOURCE / (s + '.json')))
        check(set(data[s]) <= set(source) and (s != 'validation' or set(data[s]) == set(source)), 'Wrong source split')
        for item, row in data[s].items():
            check(all(source[item][k] == row[k] for k in same_fields), f'Frozen input differs: {item}')
            check(len(row['head']) == len(set(row['head'])), f'Duplicate candidates: {item}')
            if row['upstream_ok']:
                check(len(row['head']) == len(row['documents']) == 10 and row['teacher_ok'], f'Invalid head: {item}')
    check(all(data['validation'][i] == r for i, r in data['teacher_validation'].items()), 'Teacher/dev cohorts differ')
    check(all(r['eligible_for_gold_ranking_loss'] for r in data['train'].values()), 'Invalid training cohort')
    tr, va = data['train'].values(), data['validation'].values()
    for key in ('repository', 'query_sha256', 'id'):
        check({r[key] for r in tr}.isdisjoint(r[key] for r in va), f'Train/dev overlap: {key}')
    return data


def metrics(row, scores):
    head = row['head']
    check(len(scores) == (len(head) if row['upstream_ok'] else 0), f'Score count: {row["id"]}')
    check(all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in scores),
          'Nonfinite or invalid score')
    gold = set(row['gold'])
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [k for k, i in enumerate(order[:10], 1) if head[i] in gold]
    ap = sum(j / k for j, k in enumerate(ranks, 1)) / len(gold) if gold else 0.
    return {'Top1': int(1 in ranks), 'MAP@10': ap, 'Top10': int(bool(ranks))}


def verify_metrics(actual, stored):
    check(all(math.isclose(actual[k], stored[v], abs_tol=1e-10, rel_tol=0) for k, v in KEYS.items()),
          'Independent per-report metrics disagree with stored values')


def summary(measures):
    return {k: fmean(m[k] for m in measures.values()) for k in KEYS}


def project_summary(rows, measures):
    projects = defaultdict(dict)
    for i, m in measures.items():
        projects[rows[i]['repository']][i] = m
    by = {p: {'n': len(v), **summary(v)} for p, v in sorted(projects.items())}
    return {'n': len(measures), **summary(measures), 'project_macro': summary(by), 'by_project': by}


def paired(current, reference):
    check(set(current) == set(reference) and bool(current), 'Unpaired comparison')
    ids = sorted(current)
    differences = np.array([[current[i][k] - reference[i][k] for k in KEYS] for i in ids])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(20):
        ix = rng.integers(len(ids), size=(500, len(ids)))
        boot.extend(differences[ix].mean(axis=1))
    intervals = np.quantile(boot, [.025, .975], axis=0)
    return {'n': len(ids), 'delta': dict(zip(KEYS, differences.mean(axis=0).tolist())),
            'ci95': dict(zip(KEYS, intervals.T.tolist())),
            'top1_corrected': int((differences[:, 0] > 0).sum()), 'top1_broken': int((differences[:, 0] < 0).sum())}


def verify_predictions(path, rows):
    payload = read(path)
    recs = indexed(payload['records'])
    check(set(recs) == set(rows), f'Wrong prediction cohort: {path}')
    scores, measures = {}, {}
    for i, r in rows.items():
        entry = recs[i]
        check(entry['position'] == r['position'] and entry['repository'] == r['repository'], f'Prediction identity: {i}')
        scores[i] = entry['scores']
        measures[i] = metrics(r, scores[i])
        verify_metrics(measures[i], entry['metrics']['1.0'])
    check(all(math.isclose(v, payload['summary']['1.0'][k], abs_tol=1e-10) for k, v in summary(measures).items()),
          f'Independent aggregate differs: {path}')
    return scores, measures


def agreement(teacher, student, rows):
    """Macro by report; a tied student prediction against a strict preference receives half credit."""
    acc = {k: [] for k in ('all', 'gold_posneg')}
    votes = {k: [0., 0, 0] for k in acc}
    top, overlap = [], []
    for i, t in teacher.items():
        s = student[i]
        check(len(s) == len(t) and bool(t), f'Agreement scope: {i}')
        gold = set(rows[i]['gold'])
        labels = [p in gold for p in rows[i]['head']]
        top_t = {j for j, x in enumerate(t) if x == max(t)}
        top_s = {j for j, x in enumerate(s) if x == max(s)}
        common = len(top_t & top_s)
        top.append(common / (len(top_s) * len(top_t)))
        overlap.append(common / len(top_s))
        per = {k: [] for k in acc}
        for a, b in itertools.combinations(range(len(t)), 2):
            subsets = ['all', 'gold_posneg'] if labels[a] != labels[b] else ['all']
            for key in subsets:
                votes[key][2] += 1
                if t[a] == t[b]:
                    continue
                credit = .5 if s[a] == s[b] else float((s[a] > s[b]) == (t[a] > t[b]))
                votes[key][0] += credit
                votes[key][1] += 1
                per[key].append(credit)
        for key, values in per.items():
            if values:
                acc[key].append(fmean(values))
    return {'reports': len(teacher), 'expected_exact_top1': fmean(top),
            'student_top1_in_teacher_top_set': fmean(overlap),
            'pairs': {k: {'report_macro': fmean(acc[k]) if acc[k] else None, 'contributing_reports': len(acc[k]),
                          'pooled': count / strict if strict else None, 'strict': strict, 'eligible': total,
                          'teacher_ties': total - strict}
                      for k, (count, strict, total) in votes.items()}}


def teachers(out, data):
    bundle = read(out / 'teacher_results.json')
    check(bundle['complete'] and bundle['scored_files'] == bundle['total_files'] == 800,
          'Teacher data collection did not complete')
    recs = indexed(bundle['records'])
    check(set(recs) == set(data['train']) | set(data['teacher_validation']), 'Pointwise teacher cohort differs')
    all_scores, report = {}, {}
    for split in ('train', 'teacher_validation'):
        rows = data[split]
        joint, single, m_joint, m_single = {}, {}, {}, {}
        top_ties, expected, best, worst = [], [], [], []
        for i, row in rows.items():
            r = recs[i]
            check(r['position'] == row['position'] and r['split'] == split and r['head'] == row['head'],
                  f'Pointwise id/path binding: {i}')
            check(len(r['files']) == len(r['scores']) == 10 and
                  all(f['index'] == j and f['path'] == r['head'][j] and f['score'] == r['scores'][j]
                      for j, f in enumerate(r['files'])), f'Pointwise files/scores mismatch: {i}')
            check(all(type(v) is int and 0 <= v <= 100 for v in r['scores']), f'Invalid pointwise scale: {i}')
            check(sorted(row['teacher_ranks']) == list(range(10)), f'Invalid joint teacher order: {i}')
            joint[i], single[i] = [-r for r in row['teacher_ranks']], r['scores']
            m_joint[i], m_single[i] = metrics(row, joint[i]), metrics(row, single[i])
            verify_metrics(m_joint[i], row['teacher_metrics'])
            top = [p in set(row['gold']) for j, p in enumerate(row['head']) if single[i][j] == max(single[i])]
            expected.append(fmean(top))
            best.append(int(any(top)))
            worst.append(int(all(top)))
            top_ties.append(int(len(top) > 1))
        all_scores[split] = {'joint': joint, 'pointwise': single}
        report[split] = {'joint': project_summary(rows, m_joint), 'pointwise': project_summary(rows, m_single),
                         'pointwise_minus_joint': paired(m_single, m_joint), 'pointwise_top_tied_reports': sum(top_ties),
                         'pointwise_uniform_tie_Top1': fmean(expected), 'pointwise_tie_bounds': [fmean(worst), fmean(best)],
                         'joint_teacher_vs_pointwise_teacher': agreement(single, joint, rows)}
    return all_scores, report


def audit_teacher_training(out, train, scores):
    manifest_path = out / 'teacher_data_manifest.json'
    manifest = read(manifest_path)
    paths = {'scores_sha256': out / 'data/pointwise_scores.json', 'protocol_sha256': out / 'protocol.json',
             'teacher_training_snapshot_sha256': out / 'teacher_training_snapshot.json',
             'teacher_manifest_sha256': out / 'teacher_manifest.json',
             'teacher_scheduler_amendment_sha256': out / 'teacher_scheduler_amendment.json'}
    hashes = {k: sha(p) for k, p in paths.items()}
    check(all(manifest[k] == v for k, v in hashes.items()) and manifest['train_reports'] == len(train) == 50 and
          manifest['development_scores_enter_training'] is False, 'Training snapshot manifest differs')
    amendment = read(paths['teacher_scheduler_amendment_sha256'])
    cfg = read(paths['protocol_sha256'])['config']
    check(amendment['protocol_sha256'] == hashes['protocol_sha256'] and
          amendment['original_manifest_sha256'] == hashes['teacher_manifest_sha256'] and
          amendment['content_changes'] is False and amendment['max_api_attempts'] == cfg['max_api_attempts'] and
          bool(amendment['policy']), 'Scheduling amendment modified the experiment or is misbound')
    saved = read(paths['scores_sha256'])
    snap = read(paths['teacher_training_snapshot_sha256'])
    snapshot = indexed(snap['records'])
    final = read(out / 'teacher_results.json')
    final_rows = indexed(final['records'])
    progress = snap['source_progress']
    check(500 <= progress['scored_files'] <= final['scored_files'] and progress['scored_files'] <=
          progress['attempts'] <= final['attempts'] <= cfg['max_api_attempts'], 'Invalid snapshot progress')
    check(set(saved) == set(snapshot) == set(train) == set(scores) and
          all(r['split'] == 'train' and r == final_rows[i] and r['scores'] == saved[i] == scores[i]
              for i, r in snapshot.items()), 'Training scores contain development data or changed after snapshot')
    return {'teacher_data_manifest_sha256': sha(manifest_path), 'training_teacher_files_sha256': hashes,
            'training_snapshot_source_progress': progress, 'verified_teacher_training_reports': len(snapshot),
            'development_scores_enter_training': False}


def audit_trials(out, train, scores):
    frozen = read(out / 'protocol.json')
    cfg = frozen['config']
    check(cfg['seed'] == SEED and cfg['epochs'] == cfg['primary_epoch'] == 2 and cfg['primary_student_weight'] == 1
          and cfg['minimum_map_gain'] == .003 and cfg['arms'] == list(ARMS), 'Primary analysis plan differs')
    for path, expected in frozen['files_sha256'].items():
        check(sha(Path(path)) == expected, f'Frozen dependency changed: {path}')
    model_files = {Path(p).name: h for p, h in frozen['model_files_sha256'].items()}
    teacher_audit = audit_teacher_training(out, train, scores)
    initial, orders, audit = set(), defaultdict(set), {}
    probe = read(out / 'trials/gold_control/base_probe.json')
    identity = read(out / 'trials/gold_control/protocol.json')['base_model']['files_sha256']
    check(all(identity.get(k) == v for k, v in model_files.items()), 'Base model differs from frozen files')
    for arm in ARMS:
        trial = out / 'trials' / arm
        protocol = read(trial / 'protocol.json')
        check(read(trial / 'status.json')['stage'] == 'completed' and protocol['config'] == cfg and
              protocol['dataset_protocol_sha256'] == sha(out / 'protocol.json') and protocol['arm'] == arm and
              protocol['seed'] == SEED and protocol['base_model']['files_sha256'] == identity and
              protocol['teacher_data_manifest_sha256'] ==
              (teacher_audit['teacher_data_manifest_sha256'] if arm == 'pointwise_teacher' else None),
              f'Wrong or incomplete training protocol: {arm}')
        other = read(trial / 'base_probe.json')
        check(other['id'] == probe['id'] and len(other['scores']) == len(probe['scores']) == 10 and
              all(abs(a-b) <= 1e-4 for a, b in zip(other['scores'], probe['scores'])), f'Initial scores differ: {arm}')
        initial.add(protocol['initial_adapter_sha256'])
        audit[arm] = {'protocol_sha256': sha(trial / 'protocol.json')}
        trial_summary = read(trial / 'summary.json')
        check(trial_summary['steps'] == cfg['epochs'] * math.ceil(len(train) / cfg['accumulate_reports']),
              f'Wrong number of optimizer updates: {arm}')
        for epoch in (1, 2):
            path = trial / f'epoch{epoch}_order.json'
            ids = read(path)
            check(len(ids) == len(train) and set(ids) == set(train), f'Training samples differ: {arm}')
            orders[epoch].add(tuple(ids))
            audit[arm][path.name] = sha(path)
            check(trial_summary['order_sha256'][path.name] == sha(path), f'Order hash differs: {path}')
        adapter = trial / 'epoch2' / 'adapter'
        audit[arm]['adapter_sha256'] = sha(adapter / 'adapter.safetensors')
        ac = read(adapter / 'adapter_config.json')
        check(ac['adapter_sha256'] == audit[arm]['adapter_sha256'] and
              ac['base_files_sha256'] == identity and ac['protocol_sha256'] == sha(adapter.parent / 'protocol.json'),
              f'Final adapter digest mismatch: {arm}')
        for name in ('validation_epoch2.json', 'train_final.json'):
            audit[arm][name] = sha(trial / name)
    check(len(initial) == 1 and len(next(iter(initial))) == 64 and all(len(s) == 1 for s in orders.values()),
          'Different initialization or training order across arms')
    return {'shared_initial_adapter_sha256': next(iter(initial)), 'shared_order': True, 'arms': audit,
            'analysis_script_sha256': sha(Path(__file__)), 'frozen_file_hashes_verified': len(frozen['files_sha256']),
            **teacher_audit}


def markdown(result):
    val = result['student_validation']
    delta = result['paired_validation']
    lines = ['# 单文件教师小实验', '', '50 条训练报告、1 个种子、固定第 2 轮；开发集 167 条，不选择融合权重。', '',
             '| 4B 模型 | Top1 | MAP@10 | Top10 | 项目宏均 Top1 | 项目宏均 MAP@10 |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, s in val.items():
        m = s['project_macro']
        lines.append(f"| {arm} | {s['Top1']:.2%} | {s['MAP@10']:.5f} | {s['Top10']:.2%} | "
                     f"{m['Top1']:.2%} | {m['MAP@10']:.5f} |")
    lines.extend(['', '## 学生差值', '', '差值按同一报告配对；括号为 10,000 次按报告抽样的百分位区间。'
                  '单种子、小样本且观察过开发集，不覆盖跨种子/新项目不确定性。', '',
                  '| 比较 | ΔTop1 | ΔMAP@10 | 首位纠正/破坏 |', '|---|---:|---:|---:|'])
    for name, d in delta.items():
        t, m = d['ci95']['Top1'], d['ci95']['MAP@10']
        lines.append(f"| {name} | {d['delta']['Top1']:+.2%} [{t[0]:+.2%}, {t[1]:+.2%}] | "
                     f"{d['delta']['MAP@10']:+.5f} [{m[0]:+.5f}, {m[1]:+.5f}] | "
                     f"{d['top1_corrected']}/{d['top1_broken']} |")
    lines.extend(['', '## 教师质量', '', '两教师看同一批报告和候选。联合教师一次排列，单文件教师独立打分。'
                  '两种提示和输出格式也不同，此对照不能单独证明差异源于跨文件推理。', '',
                  '| 样本 | 教师 | Top1 | MAP@10 | Top10 |', '|---|---|---:|---:|---:|'])
    for split, t in result['teacher_quality'].items():
        for arm in ('joint', 'pointwise'):
            s = t[arm]
            lines.append(f"| {split} (n={s['n']}) | {arm} | {s['Top1']:.2%} | {s['MAP@10']:.5f} | {s['Top10']:.2%} |")
    lines.extend(['', '定位指标同分按冻结候选顺序打破。单文件教师若对首位并列均匀打破：'])
    for split, t in result['teacher_quality'].items():
        lines.append(f"- {split}：{t['pointwise_top_tied_reports']} 条首位并列，预期 Top1 "
                     f"{t['pointwise_uniform_tie_Top1']:.2%}。")
    lines.extend(['', '## 教师偏好拟合', '', '每报告先求一致率，再做宏平均；教师同分跳过，学生同分记 0.5。'
                  '首位一致率为双方各自均匀打破最高分平局时选中同一文件的概率。'
                  '不同教师可比较的候选对不完全相同。', '',
                  '| 样本 | 学生 | 参照教师 | 全部严格对 | 正负严格对 | 首位一致 |',
                  '|---|---|---|---:|---:|---:|'])
    for split, arms in result['fidelity'].items():
        for arm, refs in arms.items():
            for ref, m in refs.items():
                a, b = [m['pairs'][p]['report_macro'] for p in ('all', 'gold_posneg')]
                fmt = lambda x: 'NA' if x is None else f'{x:.2%}'
                lines.append(f"| {split} | {arm} | {ref} | {fmt(a)} | {fmt(b)} | {m['expected_exact_top1']:.2%} |")
    gate = result['engineering_gate']['passed']
    lines.extend(['', '## 筛选结论', '', ('通过' if gate else '未通过') +
                  '固定工程门槛：相对两组对照 Top1 均不下降且 MAP@10 均至少增加 0.003。'
                  '这是开发集筛选，不是显著性证明；不自动扩展实验。', ''])
    return '\n'.join(lines)


def run(out, teachers_only):
    data = load_data(out)
    targets, quality = teachers(out, data)
    if teachers_only:
        dump(out / 'teacher_quality.json', quality)
        return
    audit = audit_trials(out, data['train'], targets['train']['pointwise'])
    paths = [out / 'protocol.json', out / 'teacher_results.json',
             *(out / 'data' / (s + '.json') for s in data)]
    audit['input_sha256'] = {str(p.relative_to(out)): sha(p) for p in paths}
    base = out / 'trials/gold_control/validation_epoch0.json'
    audit['base_validation_sha256'] = sha(base)
    all_scores, all_gold = {'train': {}, 'validation': {}}, {'train': {}, 'validation': {}}
    all_scores['validation']['base'], all_gold['validation']['base'] = verify_predictions(base, data['validation'])
    base_train = out / 'base_train.json'
    base_audit = read(out / 'base_train_audit.json')
    check(base_audit['predictions_sha256'] == sha(base_train) and
          base_audit['source_protocol_sha256'] == sha(out / 'protocol.json') and
          base_audit['optimizer_steps'] == 0 and base_audit['initial_probe_matches_control'],
          'Initial training predictions differ from the experiment base')
    audit['base_train_sha256'] = sha(base_train)
    all_scores['train']['base'], all_gold['train']['base'] = verify_predictions(base_train, data['train'])
    probe = read(out / 'trials/gold_control/base_probe.json')
    check(all_scores['validation']['base'][probe['id']] == probe['scores'], 'Paired baseline and probe differ')
    for arm in ARMS:
        for split, file in [('train', 'train_final.json'), ('validation', 'validation_epoch2.json')]:
            all_scores[split][arm], all_gold[split][arm] = verify_predictions(out / 'trials' / arm / file, data[split])
    fidelity = {}
    for split in targets:
        scores = all_scores['train' if split == 'train' else 'validation']
        fidelity[split] = {arm: {name: agreement(t, s, data[split]) for name, t in targets[split].items()}
                           for arm, s in scores.items()}
    m_dev = all_gold['validation']
    diffs = {f'{cur} minus {ref}': paired(m_dev[cur], m_dev[ref]) for cur, ref in
             [('pointwise_teacher', 'gold_control'), ('pointwise_teacher', 'joint_teacher'), ('joint_teacher', 'gold_control'),
              *((arm, 'base') for arm in ARMS)]}
    gate = all(diffs[f'pointwise_teacher minus {ref}']['delta']['Top1'] >= -1e-12 and
               diffs[f'pointwise_teacher minus {ref}']['delta']['MAP@10'] >= .003 - 1e-12 for ref in ARMS[:2])
    for methods in all_gold.values():
        for i in next(iter(methods.values())):
            check(len({v[i]['Top10'] for v in methods.values()}) == 1, 'Top10 changed for fixed candidate set')
    result = {'seed': SEED, 'epoch': 2, 'fusion_student_weight': 1., 'teacher_quality': quality, 'fidelity': fidelity,
              'student_validation': {a: project_summary(data['validation'], m) for a, m in m_dev.items()},
              'student_train': {a: project_summary(data['train'], m) for a, m in all_gold['train'].items()},
              'paired_validation': diffs, 'engineering_gate': {'passed': gate, 'min_delta_map': .003,
              'min_delta_top1': 0, 'references': list(ARMS[:2])}, 'artifact_audit': audit}
    dump(out / 'final_report.json', result)
    with (out / 'comparison.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['cohort', 'method', 'n', *KEYS])
        for split in ('train', 'validation'):
            for arm, m in result['student_' + split].items():
                w.writerow([split, arm, m['n'], *(m[k] for k in KEYS)])
        for split, t in quality.items():
            for model in ('joint', 'pointwise'):
                m = t[model]
                w.writerow([split, model + '_labeler', m['n'], *(m[k] for k in KEYS)])
    (out / 'report.md').write_text(markdown(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', '--output', type=Path, default=DEFAULT)
    parser.add_argument('--teachers-only', action='store_true')
    args = parser.parse_args()
    run(args.out.resolve(), args.teachers_only)
