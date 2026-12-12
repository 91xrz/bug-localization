"""Evaluate the capped pilot: 50 labeled reports, the same 30 auxiliary teacher targets."""
import argparse
import csv
import hashlib
import json
import math
import re
import shlex
from pathlib import Path
from statistics import fmean

from analyze_pointwise_pilot import (DEFAULT, KEYS, ROOT, SEED, agreement, check, dump, indexed, markdown,
                                     metrics, paired, project_summary, read, sha, verify_metrics, verify_predictions)


ARMS = ('gold_control', 'joint_teacher_limited', 'pointwise_teacher_limited')
SECONDARY = 'joint_teacher'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def source_data(out):
    old = read(out / 'protocol.json')
    limited = read(out / 'limited_protocol.json')
    cfg = old['config']
    check(limited['source_protocol_sha256'] == sha(out / 'protocol.json') and limited['config'] == cfg and
          limited['limited_arms'] == list(ARMS) and cfg['seed'] == SEED and cfg['minimum_map_gain'] == .003 and
          cfg['primary_epoch'] == cfg['epochs'] == 2 and cfg['primary_student_weight'] == 1, 'Protocol changed')
    for manifest in (old, limited):
        for p, value in manifest['files_sha256'].items():
            check(sha(Path(p)) == value, f'Frozen file changed: {p}')
    data = {s: indexed(read(out / 'data' / (s + '.json'))) for s in ('train', 'validation')}
    tr, va = data['train'], data['validation']
    check(len(tr) == 50 and len(va) == 167 and set(tr).isdisjoint(va), 'Unexpected report cohort')
    for key in ('repository', 'query_sha256'):
        check({r[key] for r in tr.values()}.isdisjoint(r[key] for r in va.values()), 'Data overlap: ' + key)
    check(limited['teacher_ids'] == list(tr)[:30], 'Teacher subset not the first 30 original training IDs')
    return old, limited, data


def raw_audit(out, row, rec):
    for j, (path, f) in enumerate(zip(row['head'], rec['files'], strict=True)):
        check(f['index'] == j and f['path'] == path and type(f['score']) is int and 0 <= f['score'] <= 100 and
              f['score'] == rec['scores'][j], 'Invalid file scoring record')
        folder = out / 'teacher_calls' / f"{row['position']:04d}" / f'{j:02d}'
        request = read(folder / 'request.json')
        check(digest(request['payload']) == request['payload_sha256'] == f['payload_sha256'], 'Request hash mismatch')
        texts = request['payload']['input'][0]['content']
        check(texts == [{'type': 'input_text', 'text': 'BUG REPORT:\n' + row['query'] +
                         '\n\nCANDIDATE FILE:\n' + row['documents'][j]}] and len(request['payload']['input']) == 1,
              'Wrong report/candidate evidence in teacher input')
        ok = [a for p in folder.glob('attempt_*.json') if (a := read(p))['status'] == 'ok']
        check(len(ok) == 1 and ok[0]['payload_sha256'] == f['payload_sha256'] and
              ok[0]['response_sha256'] == f['response_sha256'] == digest(ok[0]['response']) and
              ok[0]['judgment'] == {'score': f['score'], 'rationale': f['rationale']}, 'Raw teacher response mismatch')
        contents = [part['text'] for item in ok[0]['response']['output'] if item['type'] == 'message'
                    for part in item.get('content', []) if part['type'] == 'output_text']
        check(json.loads(''.join(contents)) == ok[0]['judgment'], 'Stored judgment differs from response text')


def teacher_subset(out, limited, rows):
    paths = {'teacher_snapshot_sha256': out / 'teacher_training_snapshot_limited.json',
             'teacher_scores_sha256': out / 'data/pointwise_scores_limited.json'}
    check(all(sha(p) == limited[k] for k, p in paths.items()), 'Teacher training targets changed')
    ids = limited['teacher_ids']
    snap = read(paths['teacher_snapshot_sha256'])
    snapshot = indexed(snap['records'])
    single = read(paths['teacher_scores_sha256'])
    check(set(snapshot) == set(single) == set(ids), 'Teacher subset includes missing or extra reports')
    src = read(out / 'teacher_results_at_stop.json')
    collected = indexed(src['records'])
    check(set(snap['excluded_completed_report_ids']) == set(collected) - set(ids) and
          snap['source_progress'] == {'scored_files': src['scored_files'], 'attempts': src['attempts']} and
          src['attempts'] <= limited['config']['max_api_attempts'] and
          read(out / 'collection_stopped_for_small_pilot.json')['no_in_flight_requests_at_stop'] is True and
          limited['amended_before_limited_teacher_students_trained'] is True, 'Scope adjustment audit failed')
    joint, js, ps, expected, lo, hi, tied = {}, {}, {}, [], [], [], []
    for i in ids:
        r, s = rows[i], snapshot[i]
        check(s == collected[i] and s['split'] == 'train' and s['position'] == r['position'] and
              s['head'] == r['head'] and len(s['head']) == len(s['scores']) == 10 and s['scores'] == single[i],
              'Teacher training data not aligned with stored requests')
        raw_audit(out, r, s)
        check(sorted(r['teacher_ranks']) == list(range(10)), 'Invalid joint teacher order')
        joint[i] = [-v for v in r['teacher_ranks']]
        js[i], ps[i] = metrics(r, joint[i]), metrics(r, single[i])
        verify_metrics(js[i], r['teacher_metrics'])
        top = [p in r['gold'] for j, p in enumerate(r['head']) if single[i][j] == max(single[i])]
        expected.append(fmean(top)); lo.append(all(top)); hi.append(any(top)); tied.append(len(top) > 1)
    quality = {'joint': project_summary(rows, js), 'pointwise': project_summary(rows, ps),
               'pointwise_minus_joint': paired(ps, js), 'pointwise_top_tied_reports': sum(tied),
               'pointwise_uniform_tie_Top1': fmean(expected), 'pointwise_tie_bounds': [fmean(lo), fmean(hi)],
               'joint_teacher_vs_pointwise_teacher': agreement(single, joint, rows)}
    return {'joint': joint, 'pointwise': single}, quality, {
        'verified_scores': 300, 'selected_training_reports': 30,
        'stored_reports_at_collection_stop': len(collected), 'stored_files_at_collection_stop': src['scored_files'],
        'attempts_at_collection_stop': src['attempts'], 'unused_complete_reports': len(collected) - 30,
        'unused_successful_scores': src['scored_files'] - 300}


def audit_trials(out, old, limited, train):
    sig, lsig = sha(out / 'protocol.json'), sha(out / 'limited_protocol.json')
    cfg = old['config']
    gold = out / 'trials/gold_control'
    gold_protocol = read(gold / 'protocol.json')
    init = gold_protocol['initial_adapter_sha256']
    model_files = gold_protocol['base_model']['files_sha256']
    check(all(model_files[Path(p).name] == v for p, v in old['model_files_sha256'].items()), 'Base model differs')
    gold_probe = read(gold / 'base_probe.json')
    results, orders, subset_hashes = {}, {}, set()
    for arm in (*ARMS, SECONDARY):
        path = out / 'trials' / arm
        cp = read(path / 'protocol.json')
        check(read(path / 'status.json')['stage'] == 'completed' and cp['arm'] == arm and cp['seed'] == SEED and
              cp['config'] == cfg and cp['dataset_protocol_sha256'] == sig and cp['initial_adapter_sha256'] == init
              and cp['base_model']['files_sha256'] == model_files and cp['eligible_training_reports'] == len(train),
              f'Trial state, inputs or initialization: {arm}')
        if arm in ARMS[1:]:
            check(cp['limited_protocol_sha256'] == lsig and cp['teacher_ids_sha256'] == digest(limited['teacher_ids']) and
                  cp['teacher_supervised_reports'] == 30,
                  f'Wrong limited protocol: {arm}')
            subset_hashes.add(cp['teacher_ids_sha256'])
        probe = read(path / 'base_probe.json')
        check(probe['id'] == gold_probe['id'] and len(probe['scores']) == len(gold_probe['scores']) == 10 and
              all(abs(a-b) <= 1e-4 for a, b in zip(probe['scores'], gold_probe['scores'])), 'Base scores differ')
        if arm in ARMS[1:]:
            check(probe['scores'] == gold_probe['scores'], 'Limited-arm initial scores differ')
        trial = read(path / 'summary.json')
        check(trial['steps'] == cfg['epochs'] * math.ceil(len(train) / cfg['accumulate_reports']) == 26,
              'Optimizer budget differs')
        for ep in (1, 2):
            op = path / f'epoch{ep}_order.json'
            ids = read(op)
            orders.setdefault(ep, ids)
            check(len(ids) == 50 and set(ids) == set(train) and ids == orders[ep] and
                  trial['order_sha256'][op.name] == sha(op), 'Training set, ordering or checksum differs')
        target = path / 'epoch2/adapter'
        ac = read(target / 'adapter_config.json')
        check(ac['adapter_sha256'] == sha(target / 'adapter.safetensors') and
              ac['protocol_sha256'] == sha(target.parent / 'protocol.json') and ac['base_files_sha256'] == model_files,
              'Trained checkpoint binding differs')
        results[arm] = {'protocol_sha256': sha(path / 'protocol.json'), 'order_sha256': trial['order_sha256'],
                        'adapter_sha256': ac['adapter_sha256'], 'train_final_sha256': sha(path / 'train_final.json'),
                        'validation_epoch2_sha256': sha(path / 'validation_epoch2.json')}
    check(len(subset_hashes) == 1, 'Auxiliary subsets differ')
    return {'trials': results, 'initial_adapter_sha256': init, 'teacher_ids_sha256': next(iter(subset_hashes)),
            'matched_order_both_epochs': True, 'source_protocol_sha256': sig, 'limited_protocol_sha256': lsig,
            'analysis_sha256': sha(Path(__file__)), 'shared_analysis_helpers_sha256':
            sha(Path(__file__).with_name('analyze_pointwise_pilot.py'))}


PATCH_HEADER = re.compile(r'(?m)^diff --git a/|^--- a/|^\+\+\+ b/')


def patch_sensitivity(rows, measures):
    flagged = []
    for i, row in rows.items():
        paths = set()
        matches = list(PATCH_HEADER.finditer(row['query']))
        if not matches:
            continue
        for hit in matches:
            line = row['query'][hit.start():].splitlines()[0]
            fields = shlex.split(line)[2:] if line.startswith('diff --git ') else [line[4:].split('\t')[0].strip()]
            paths.update(p[2:] for p in fields if p.startswith(('a/', 'b/')))
        flagged.append({'id': i, 'patch_paths': sorted(paths), 'exact_gold_paths': sorted(paths & set(row['gold']))})
    excluded = {r['id'] for r in flagged}
    cohorts = {}
    for name, ids in [('all', list(rows)), ('without_patch_headers', [i for i in rows if i not in excluded])]:
        if not ids:
            continue
        subset = {arm: {i: measures[arm][i] for i in ids} for arm in ARMS}
        cohorts[name] = {'n': len(ids), 'models': {arm: project_summary(rows, m) for arm, m in subset.items()},
                         'paired': {a + ' minus ' + b: paired(subset[a], subset[b]) for a, b in
                                    [(ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[1], ARMS[0])]}}
    return {'posthoc': True, 'used_for_selection_or_gate': False, 'pattern': PATCH_HEADER.pattern,
            'marked_count': len(flagged), 'exact_gold_path_count': sum(bool(r['exact_gold_paths']) for r in flagged),
            'marked': flagged, 'cohorts': cohorts}


def sensitivity_markdown(a):
    lines = ['', '## 附录：报告补丁头敏感性（事后）', '',
             f"按正文行首模式 `{a['pattern']}` 标出 {a['marked_count']} 条报告；其中 {a['exact_gold_path_count']} 条"
             '的补丁头含与真实修复文件完全一致的路径。报告者可能自行提供了诊断或建议补丁；未核实报告编辑时间，'
             '也未核实建议与最终修复是否相同，因此这些线索不证明时序泄漏。没有修改输入或重跑训练。', '']
    for r in a['marked']:
        paths = ', '.join(r['exact_gold_paths']) or '无完全匹配路径'
        lines.append(f"- `{r['id']}`：{paths}")
    lines += ['', '| 样本 | 学生 | Top1 | MAP@10 |', '|---|---|---:|---:|']
    for name, c in a['cohorts'].items():
        for arm, s in c['models'].items():
            lines.append(f"| {name} ({c['n']}) | {arm} | {s['Top1']:.2%} | {s['MAP@10']:.5f} |")
    lines += ['', '| 样本 | 配对比较 | ΔTop1 | ΔMAP@10 |', '|---|---|---:|---:|']
    for name, c in a['cohorts'].items():
        for contrast, s in c['paired'].items():
            delta = s['delta']
            lines.append(f"| {name} ({c['n']}) | {contrast} | {delta['Top1']:+.2%} | {delta['MAP@10']:+.5f} |")
    lines += ['', '排除后的子集不参与主门槛，不替代完整 167 条开发报告的主分析。', '']
    return '\n'.join(lines)


def run(out):
    old, limited, data = source_data(out)
    targets, teacher, collection = teacher_subset(out, limited, data['train'])
    audit = audit_trials(out, old, limited, data['train'])
    scores, gold = {}, {}
    base_audit = read(out / 'base_train_audit.json')
    check(base_audit['source_protocol_sha256'] == audit['source_protocol_sha256'] and
          base_audit['predictions_sha256'] == sha(out / 'base_train.json') and base_audit['optimizer_steps'] == 0
          and base_audit['initial_probe_matches_control'] is True, 'Training base prediction identity differs')
    for split, file in [('train', 'train_final.json'), ('validation', 'validation_epoch2.json')]:
        scores[split], gold[split] = {}, {}
        base = out / ('base_train.json' if split == 'train' else 'trials/gold_control/validation_epoch0.json')
        for arm in ('base', *ARMS, SECONDARY):
            prediction = base if arm == 'base' else out / 'trials' / arm / file
            scores[split][arm], gold[split][arm] = verify_predictions(prediction, data[split])
        audit[split + '_base_sha256'] = sha(base)
        for i in data[split]:
            check(len({m[i]['Top10'] for m in gold[split].values()}) == 1, 'Fixed candidate membership changed')
    refs = {arm: {name: agreement(t, scores['train'][arm], data['train']) for name, t in targets.items()}
            for arm in ('base', *ARMS)}
    gm = gold['validation']
    comparisons = [(ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[1], ARMS[0]), *((a, 'base') for a in ARMS)]
    diffs = {a + ' minus ' + b: paired(gm[a], gm[b]) for a, b in comparisons}
    gate = all(diffs[ARMS[2] + ' minus ' + a]['delta']['Top1'] >= -1e-12 and
               diffs[ARMS[2] + ' minus ' + a]['delta']['MAP@10'] >= .003 - 1e-12 for a in ARMS[:2])
    result = {'scope': '50 gold supervision reports; same first 30 training reports receive teacher loss in both teacher arms; '
              '167 historically observed development reports; no new teacher validation; original joint50 is secondary only.',
              'collection': collection, 'teacher_quality': {'train30': teacher}, 'fidelity': {'train30': refs},
              'seed': SEED, 'epoch': 2, 'fusion_student_weight': 1., 'paired_validation': diffs,
              'engineering_gate': {'passed': gate, 'min_delta_top1': 0, 'min_delta_map': .003, 'references': list(ARMS[:2])},
              'artifact_audit': audit, 'secondary_joint50': {s: project_summary(data[s], gold[s][SECONDARY]) for s in data},
              'posthoc_patch_sensitivity': patch_sensitivity(data['validation'], gm)}
    for split in data:
        result['student_' + split] = {a: project_summary(data[split], gold[split][a]) for a in ('base', *ARMS)}
    dump(out / 'limited_report.json', result)
    with (out / 'limited_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['analysis', 'cohort', 'method', 'n', *KEYS])
        for split in data:
            for arm, m in result['student_' + split].items():
                writer.writerow(['primary', split, arm, m['n'], *(m[k] for k in KEYS)])
            m = result['secondary_joint50'][split]
            writer.writerow(['secondary', split, SECONDARY, m['n'], *(m[k] for k in KEYS)])
        for arm in ('joint', 'pointwise'):
            m = teacher[arm]
            writer.writerow(['teacher_descriptive', 'train30', arm, m['n'], *(m[k] for k in KEYS)])
    body = markdown(result).replace('50 条训练报告、1 个种子、固定第 2 轮；开发集 167 条，不选择融合权重。',
            '教师接口持续限流，在得到单文件教师学生结果前缩小额外监督的规模。三组都接受同一 50 条训练报告的真实标签；'
            '两种蒸馏组只在原训练顺序的前 30 条增加教师偏好，其余 20 条仅用共同金标目标。'
            '未按教师效果挑选；其他已完成的单文件评分不纳入。只使用 1 个训练种子、固定第 2 轮，不选择融合权重。'
            '学生在历史开发集 167 条上评价，教师质量和师生一致率仅在 30 条训练报告上描述，不能估计教师泛化。'
            '这是缩小后的探索性比较，不是完成原 800 次请求的计划，也不是盲测。')
    body += (f"\n## 实际调用\n\n停止收集时共发出 {collection['attempts_at_collection_stop']} 次请求，"
             f"得到 {collection['stored_files_at_collection_stop']} 个有效文件分数。使用 30 条训练报告的 300 个分数，"
             f"另有 {collection['unused_successful_scores']} 个成功评分已保存但不用于训练或分析。"
             "原计划的 800 个单文件评分未完成。50 条报告全部使用联合教师的旧模型仅在数据文件中作为次要参照。\n")
    (out / 'limited_report.md').write_text(body + sensitivity_markdown(result['posthoc_patch_sensitivity']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', '--out', type=Path, default=DEFAULT)
    run(parser.parse_args().output.resolve())
