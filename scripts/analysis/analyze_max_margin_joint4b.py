"""Audit a fixed-Max development comparison using original0.6B versus4B joint scores."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'results/max_margin_distillation/20261203_v1'
MODELS = ('seed20261203', 'seed20261204')
METHODS = ('Max', 'C_0.6B', 'C_4B')
METRICS = ('Top1', 'Top5', 'Top10', 'MAP@10', 'MRR@10', 'Recall@10')
IDENTITY = ('id', 'position', 'dataset_row', 'repository', 'issue_id',
            'before_fix_sha', 'status', 'hard', 'gold')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def checked(path, expected):
    require(sha(path) == expected, 'Source checksum differs: ' + str(path))
    return read(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def numeric_equal(actual, expected, context):
    require(isinstance(actual, (int, float)) and math.isfinite(actual)
            and abs(actual - expected) < 1e-12, 'Numeric result differs: ' + context)


def metrics(order, gold):
    gold = set(gold)
    require(bool(gold), 'Missing gold files')
    require(len(order) == len(set(order)), 'Duplicate ranked file')
    hits = [i for i, path in enumerate(order[:10], 1) if path in gold]
    return {'Top1': int(1 in hits), 'Top5': int(any(i <= 5 for i in hits)),
            'Top10': int(bool(hits)),
            'MAP@10': sum(i / rank for i, rank in enumerate(hits, 1)) / len(gold),
            'MRR@10': 1 / hits[0] if hits else 0., 'Recall@10': len(hits) / len(gold)}


def packet_hashes(inp):
    grouped = defaultdict(list)
    ids = set()
    for doc in inp['documents']:
        require(doc['chunk_id'] not in ids, 'Duplicate selected chunk')
        ids.add(doc['chunk_id'])
        grouped[doc['file_path']].append((doc['chunk_id'], doc['embedding_text']))
    packets = {}
    for path, items in grouped.items():
        items.sort()
        packets[path] = {'file_path': path, 'chunk_ids': [i for i, _ in items],
                         'document': 'File: ' + path + '\n\n' + '\n\n'.join(
                             f'[Code fragment {n}]\n{text}' for n, (_, text) in enumerate(items, 1))}
    require(len(inp['packets']) == len(packets)
            and {p['file_path']: p for p in inp['packets']} == packets,
            'Frozen joint packets differ from selected code')
    return {path: hashlib.sha256(json.dumps({'query': inp['query'], 'packet': packet},
                                           sort_keys=True).encode()).hexdigest()
            for path, packet in packets.items()}


def fused_order(maximum, z, joint, prior):
    """Stable sorting retains Max order on equal raw fusion values."""
    require(set(joint) == set(maximum[:10]), 'Joint scores must cover exactly the fixed Max head')
    require(set(z) == set(maximum) == set(prior), 'Fusion candidate inventory differs')
    require(all(math.isfinite(v) for v in [*z.values(), *joint.values(), *prior.values()]),
            'Nonfinite fusion score')
    head = sorted(maximum[:10], key=lambda p: -(.75 * z[p] + .25 * joint[p] + 4 * prior[p]))
    return head + maximum[10:]


def reconstruct_source(case, row, inp, manifest_digest, packets):
    require(all(case[k] == row[k] for k in IDENTITY), 'Source case identity differs')
    require(case['row_sha256'] == digest(row), 'Source row digest differs')
    require(case['manifest_sha256'] == manifest_digest, 'Source manifest digest differs')
    require(case['input_sha256'] == row['input_sha256'] and case['prior'] == row['prior'],
            'Source input or prior differs')
    require(row['status'] == 'ok', 'This frozen development cohort must have400 successful reports')
    paths = row['paths']
    require(inp['new_order'] == paths and len(paths) == len(set(paths)), 'AB candidate order differs')
    docs = {d['chunk_id']: d['file_path'] for d in inp['documents']}
    chunks = {c['chunk_id']: c for c in case['chunk_scores']}
    require(len(docs) == len(inp['documents']) and len(chunks) == len(case['chunk_scores'])
            and set(docs) == set(chunks), 'Source chunk inventory differs')
    z = {}
    for cid, chunk in chunks.items():
        require(chunk['file_path'] == docs[cid] and math.isfinite(chunk['score']), 'Invalid source chunk score')
        require(0 < chunk['input_tokens'] <= 1536, 'Source chunk token budget differs')
        path = chunk['file_path']
        z[path] = max(z.get(path, -math.inf), chunk['score'])
    require(set(z) == set(paths) and z == case['max_scores'], 'Source file Max differs')
    maximum = sorted(paths, key=lambda p: -z[p])
    joint = {s['file_path']: s for s in case['joint_scores']}
    require(len(joint) == len(case['joint_scores']) and set(joint) == set(maximum[:10]),
            'Original0.6B joint head differs')
    for path, value in joint.items():
        require(value['packet_sha256'] == packets[path] and math.isfinite(value['score']),
                'Original joint packet or score differs')
    old = fused_order(maximum, z, {p: s['score'] for p, s in joint.items()}, row['prior'])
    require(case['orders'] == {'Max': maximum, 'C': old}, 'Stored Max/original-C order differs')
    old_metrics = {'Max': metrics(maximum, row['gold']), 'C_0.6B': metrics(old, row['gold'])}
    for name, saved in [('Max', 'Max'), ('C_0.6B', 'C')]:
        require(set(case['metrics'][saved]) == set(METRICS), 'Unexpected source metric fields')
        for metric in METRICS:
            numeric_equal(case['metrics'][saved][metric], old_metrics[name][metric], name + '/' + metric)
    return maximum, z, old, old_metrics


def summarize_cases(cases, model_names=MODELS):
    """Equal report weights; two seed metrics are averaged without ensembling."""
    require(tuple(model_names) == MODELS, 'Expected the two fixed selected seeds')
    n = len(cases)
    result = {}
    for model in model_names:
        values = {method: {metric: statistics.mean(c['models'][model]['metrics'][method][metric] for c in cases)
                           if n else None for metric in METRICS} for method in METHODS}
        corrected = [c['id'] for c in cases if c['models'][model]['metrics']['C_4B']['Top1'] >
                     c['models'][model]['metrics']['C_0.6B']['Top1']]
        regressed = [c['id'] for c in cases if c['models'][model]['metrics']['C_4B']['Top1'] <
                     c['models'][model]['metrics']['C_0.6B']['Top1']]
        result[model] = {'methods': values,
                         'top1_hits': {method: sum(c['models'][model]['metrics'][method]['Top1'] for c in cases)
                                       for method in METHODS},
                         'delta': {metric: values['C_4B'][metric] - values['C_0.6B'][metric] if n else None
                                   for metric in METRICS},
                         'paired_Top1': {'corrected': len(corrected), 'regressed': len(regressed),
                                         'net': len(corrected) - len(regressed),
                                         'corrected_ids': corrected, 'regressed_ids': regressed}}
    result['seed_mean'] = {
        'methods': {method: {metric: statistics.mean(result[m]['methods'][method][metric] for m in model_names)
                            if n else None for metric in METRICS} for method in METHODS},
        'top1_hits': {method: statistics.mean(result[m]['top1_hits'][method] for m in model_names)
                      for method in METHODS},
        'delta': {metric: statistics.mean(result[m]['delta'][metric] for m in model_names) if n else None
                  for metric in METRICS},
        'paired_Top1': {key + '_mean': statistics.mean(result[m]['paired_Top1'][key] for m in model_names)
                        for key in ('corrected', 'regressed', 'net')},
        'interpretation': 'Arithmetic mean of the two selected seeds; not an ensemble.'}
    return {'reports': n, 'hard': sum(c['hard'] for c in cases),
            'ordinary': sum(not c['hard'] for c in cases), 'models': result}


def normalized_teacher_identity(value):
    keys = ('files_sha256', 'torch', 'transformers', 'dtype', 'score', 'prompt_prefix', 'prompt_suffix')
    result = {k: value[k] for k in keys}
    result['score'] = result['score'].split(';', 1)[0].strip()
    return result


def report_text(summary):
    lines = ['# 固定蒸馏Max：400条开发集联合评分0.6B／4B对照', '',
             '保持已经选定的两个0.6B学生、逐块分数、Max前十、候选和先验不变；'
             '联合评分替换为冻结的原始4B，仍使用0.75z+0.25u+4p。没有追加训练或重新选模。', '',
             '| 模型 | Max Top1 | 原0.6B联合C Top1 | 4B联合C Top1 | 原C MAP@10 | 新C MAP@10 | 原Top10 | 新Top10 | ΔTop1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model, value in summary['models'].items():
        m = value['methods']
        lines.append(f"| {model} | {m['Max']['Top1']:.2%} | {m['C_0.6B']['Top1']:.2%} | "
                     f"{m['C_4B']['Top1']:.2%} | {m['C_0.6B']['MAP@10']:.6f} | "
                     f"{m['C_4B']['MAP@10']:.6f} | {m['C_0.6B']['Top10']:.2%} | "
                     f"{m['C_4B']['Top10']:.2%} | {value['delta']['Top1'] * 100:+.3f}个百分点 |")
    lines += ['', '| 范围 | 数量 | 原C Top1 | 新C Top1 | ΔTop1 | ΔMAP@10 |',
              '|---|---:|---:|---:|---:|---:|']
    for name, group in [('全部', summary), ('困难', summary['groups']['hard']),
                        ('普通', summary['groups']['ordinary'])]:
        value = group['models']['seed_mean']
        lines.append(f"| {name} | {group['reports']} | {value['methods']['C_0.6B']['Top1']:.2%} | "
                     f"{value['methods']['C_4B']['Top1']:.2%} | {value['delta']['Top1'] * 100:+.3f}个百分点 | "
                     f"{value['delta']['MAP@10']:+.6f} |")
    lines += ['', '| 种子 | 首位纠正 | 首位破坏 | 净增 |', '|---|---:|---:|---:|']
    for model in MODELS:
        p = summary['models'][model]['paired_Top1']
        lines.append(f"| {model} | {p['corrected']} | {p['regressed']} | {p['net']:+d} |")
    lines += ['', 'Top10候选集合与尾部顺序固定，因此Top10命中与Recall@10逐报告保持一致。'
              'AP@10分母使用全部金标文件。两种子平均是指标算术平均，不是模型集成。', '',
              '本次只评价已参与过模型选择的400条开发数据；这些结果是开发阶段的联合评分消融，'
              '不能作为新的独立测试结论，也没有据此修改原测试成绩或已选模型。', '',
              f"4B联合评分需求共{summary['joint_counts']['required']}个报告／文件，复用"
              f"{summary['joint_counts']['reused']}个，新增{summary['joint_counts']['fresh']}个；"
              '两个学生共享同一报告／文件的4B分数。', '']
    return '\n'.join(lines)


def analyze(output, extension):
    output, extension = Path(output).resolve(), Path(extension).resolve()
    protocol = read(extension / 'protocol.json')
    require(Path(protocol['output']).resolve() == output, 'Extension output identity differs')
    require(protocol['formula'] == '.75z+.25u+4p' and protocol['head'] == 10
            and protocol['config']['max_tokens'] == 4096, 'Frozen joint comparison rule differs')
    for path, checksum in protocol['files_sha256'].items():
        require(sha(path) == checksum, 'Frozen extension dependency differs: ' + path)
    original = read(output / 'protocol.json')
    for path, checksum in original['files_sha256'].items():
        require(sha(path) == checksum, 'Original frozen dependency differs: ' + path)
    selection = checked(output / 'selection_locked.json', protocol['selection_sha256'])
    require(selection['protocol_sha256'] == sha(output / 'protocol.json'), 'Selection protocol differs')
    selected = selection['best_student']
    selected_models = {f"seed{m['seed']}": m for m in selection['models']}
    require(set(selected_models) == set(MODELS), 'Both frozen selected seeds are required')
    for name, model in selected_models.items():
        require(sha(Path(model['adapter_path']) / 'adapter.safetensors') == model['adapter_sha256'],
                'Selected adapter changed: ' + name)
    rows_path = Path(protocol['rows_file'])
    require(rows_path.resolve() == (output / 'data/validation.json').resolve(), 'This experiment is validation-only')
    rows = checked(rows_path, protocol['rows_sha256'])
    require(len(rows) == 400 and len({r['id'] for r in rows}) == 400
            and len({r['position'] for r in rows}) == 400 and sum(r['hard'] for r in rows) == 70,
            'Expected frozen development400 with70 hard reports')
    plan = checked(extension / 'plan.json', protocol['plan_sha256'])
    require(len(plan) == 400 and {p['position'] for p in plan} == {r['position'] for r in rows},
            'Joint score plan must cover exactly the400 reports')
    bypos = {r['position']: r for r in rows}
    teacher_file = Path(protocol.get('teacher_model_identity_file',
                                    ROOT / 'results/reranker_capacity/20261202_full2294/arms/4B/model.json'))
    teacher = checked(teacher_file, protocol['teacher_model_identity_sha256'])
    teacher_identity = normalized_teacher_identity(teacher)
    if 'teacher_protocol_file' in protocol:
        checked(protocol['teacher_protocol_file'], protocol['teacher_protocol_sha256'])
    fresh_identities, historical_cases = {}, {}
    protocol_hash = sha(extension / 'protocol.json')
    cases, source_hashes, old_manifests = [], {}, {}
    joint_counts = {'required': 0, 'fresh': 0, 'reused': 0}
    checks = {'reports': 0, 'source_case_reconstructions': 0, 'new_fusion_reconstructions': 0,
              'unchanged_head_tail_checks': 0, 'unchanged_top10_recall_checks': 0}
    for item in plan:
        row = bypos[item['position']]
        require(item['id'] == row['id'] and item['input_sha256'] == row['input_sha256'], 'Plan report identity differs')
        require(Path(item['input_file']).resolve() == Path(row['input_file']).resolve(), 'Plan input path differs')
        inp = checked(row['input_file'], row['input_sha256'])
        require(all(inp[k] == row[k] for k in ('position', 'dataset_row', 'repository', 'issue_id',
                                              'before_fix_sha', 'status')), 'Frozen input identity differs')
        hashes = packet_hashes(inp)
        require(set(item['students']) == set(MODELS), 'Missing selected student in joint plan')
        sources = {}
        for name, spec in item['students'].items():
            expected_label = f"{selected_models[name]['trial']}_epoch{selected['epoch']}"
            require(spec['label'] == expected_label, 'Plan uses another student checkpoint')
            expected_folder = output / 'evaluations' / expected_label
            require(Path(spec['case_file']).resolve() == (expected_folder / 'cases' / f"{row['position']:04d}.json").resolve(),
                    'Plan source case path differs')
            require(Path(spec['manifest_file']).resolve() == (expected_folder / 'manifest.json').resolve(),
                    'Plan source manifest path differs')
            manifest = checked(spec['manifest_file'], spec['manifest_sha256'])
            require(manifest['label'] == expected_label and manifest['rows_sha256'] == digest(rows),
                    'Source manifest label or split differs')
            if name in old_manifests:
                require(old_manifests[name] == manifest, 'Source model manifest changes across reports')
            old_manifests[name] = manifest
            source = checked(spec['case_file'], spec['case_sha256'])
            require(Path(spec['case_file']).with_suffix('.sha256').read_text().strip() == spec['case_sha256'],
                    'Source case checksum sidecar differs')
            source_hashes[spec['case_file']] = spec['case_sha256']
            sources[name] = reconstruct_source(source, row, inp, digest(manifest), hashes)
            checks['source_case_reconstructions'] += 1
        required = [p for p in row['paths'] if any(p in sources[m][0][:10] for m in MODELS)]
        require(item['required_paths'] == required and item['packet_hashes'] == {p: hashes[p] for p in required},
                'Joint union or packet hashes differ from the two fixed heads')
        cached = item['cached_scores']
        require(set(cached) <= set(required), 'Cached score outside fixed head union')
        require(item['missing_paths'] == [p for p in required if p not in cached], 'Missing score plan differs')
        path = extension / 'joint_scores' / f"{row['position']:04d}.json"
        score_sha = path.with_suffix('.sha256').read_text().strip()
        scores = checked(path, score_sha)
        source_hashes[str(path)] = score_sha
        require(all(scores[k] == row[k] for k in ('id', 'position', 'input_sha256'))
                and scores['protocol_sha256'] == protocol_hash
                and scores['teacher_model_identity_sha256'] == protocol['teacher_model_identity_sha256'],
                'Joint score identity or teacher protocol differs')
        require(scores['required_paths'] == required and set(scores['scores']) == set(required),
                'Joint scores must cover exactly the planned union')
        require(scores['fresh'] == len(item['missing_paths']) and scores['reused'] == len(cached),
                'Fresh/reused joint score counts differ')
        for p, value in scores['scores'].items():
            require(value.get('file_path', p) == p and value['packet_sha256'] == hashes[p]
                    and math.isfinite(value['score']), 'Joint score input or value differs')
            require(isinstance(value['input_tokens'], int) and 0 < value['input_tokens'] <= 4096,
                    '4B joint token budget differs')
            require(math.isfinite(value['probability']) and 0 <= value['probability'] <= 1,
                    'Invalid4B score probability')
            if p in cached:
                require(value['source'] == 'historical_4B' and all(value[k] == cached[p][k] for k in
                        ('score', 'probability', 'input_tokens', 'packet_sha256', 'source')),
                        'Historical4B cached score changed')
                historical_file = value['source_case_file']
                historical_sha = value['source_case_sha256']
                if historical_file not in historical_cases:
                    historical = checked(historical_file, historical_sha)
                    historical_cases[historical_file] = (historical_sha, historical)
                known_sha, historical = historical_cases[historical_file]
                require(known_sha == historical_sha and historical['input_sha256'] == row['input_sha256']
                        and historical['model_identity_sha256'] == protocol['teacher_model_identity_sha256']
                        and all(historical[k] == row[k] for k in ('position', 'dataset_row', 'repository',
                                                                'issue_id', 'before_fix_sha', 'status')),
                        'Historical4B case/input/model identity differs')
                if 'teacher_protocol_sha256' in protocol:
                    require(historical['protocol_sha256'] == protocol['teacher_protocol_sha256'],
                            'Historical4B scoring protocol differs')
                original_scores = [v for v in historical['joint_scores'] if v['file_path'] == p]
                require(len(original_scores) == 1 and all(value[k] == original_scores[0][k] for k in
                                                        ('score', 'probability', 'input_tokens')),
                        'Cached4B value differs from the original teacher joint result')
                source_hashes[historical_file] = historical_sha
            else:
                require(value['source'] == 'fresh_4B', 'Missing score must be newly computed by4B')
                model_file = value['fresh_model_identity_file']
                identity_hash = value['fresh_model_identity_sha256']
                if model_file not in fresh_identities:
                    actual = checked(model_file, identity_hash)
                    require(normalized_teacher_identity(actual) == teacher_identity,
                            'Fresh joint scorer differs from the cached frozen4B teacher')
                    fresh_identities[model_file] = identity_hash
                require(fresh_identities[model_file] == identity_hash, 'Fresh model identity checksum changes')
        record = {k: row[k] for k in IDENTITY}
        record.update(models={}, input_sha256=row['input_sha256'], joint_score_file=str(path),
                      joint_score_sha256=score_sha)
        for name, (maximum, z, old, values) in sources.items():
            head_scores = {p: scores['scores'][p]['score'] for p in maximum[:10]}
            new = fused_order(maximum, z, head_scores, row['prior'])
            require(new[10:] == maximum[10:] and set(new[:10]) == set(maximum[:10]), 'New fusion changed membership or tail')
            values['C_4B'] = metrics(new, row['gold'])
            for metric in ('Top10', 'Recall@10'):
                require(values['Max'][metric] == values['C_0.6B'][metric] == values['C_4B'][metric],
                        'Fixed-head membership metric changed')
                checks['unchanged_top10_recall_checks'] += 1
            record['models'][name] = {'metrics': values, 'orders': {'Max': maximum, 'C_0.6B': old, 'C_4B': new},
                                      'delta': {k: values['C_4B'][k] - values['C_0.6B'][k] for k in METRICS},
                                      'source_case': item['students'][name]['case_file']}
            checks['new_fusion_reconstructions'] += 1
            checks['unchanged_head_tail_checks'] += 1
        cases.append(record)
        for key, value in [('required', len(required)), ('fresh', scores['fresh']), ('reused', scores['reused'])]:
            joint_counts[key] += value
        checks['reports'] += 1
    require({p.name for p in (extension / 'joint_scores').glob('*.json')} ==
            {f"{r['position']:04d}.json" for r in rows}, 'Unexpected joint report score inventory')
    common = ('config_sha256', 'evaluator_sha256', 'scorer_sha256', 'formula', 'head',
              'chunk_max_tokens', 'joint_max_tokens')
    require(all(old_manifests[MODELS[0]][k] == old_manifests[MODELS[1]][k] for k in common),
            'Students used different original scoring protocols')
    require(old_manifests[MODELS[0]]['formula'] == '.75z+.25u+4p'
            and old_manifests[MODELS[0]]['head'] == 10
            and old_manifests[MODELS[0]]['chunk_max_tokens'] == 1536
            and old_manifests[MODELS[0]]['joint_max_tokens'] == 4096, 'Original scoring formula differs')
    for key, actual in [('required_joint_packets', joint_counts['required']),
                        ('fresh_joint_packets', joint_counts['fresh']),
                        ('reused_joint_packets', joint_counts['reused'])]:
        require(protocol['counts'][key] == actual, 'Joint score total differs from the frozen plan')
    cases.sort(key=lambda r: r['position'])
    summary = {**summarize_cases(cases), 'status': 'completed', 'created_unix': time.time(),
               'groups': {key: summarize_cases([c for c in cases if bool(c['hard']) == flag])
                          for key, flag in [('hard', True), ('ordinary', False)]},
               'per_project': {repo: summarize_cases([c for c in cases if c['repository'] == repo])
                               for repo in sorted({c['repository'] for c in cases})},
               'joint_counts': joint_counts, 'selection': selected,
               'formula': '.75z+.25u+4p', 'fixed_Max_and_head': True,
               'scope': 'A fixed-checkpoint joint-scorer ablation on the previously used400-report development set; '
                        'not a new independent test, no model selection or training, seed mean is not an ensemble.'}
    dest = extension / 'analysis'
    save(dest / 'summary.json', summary)
    save(dest / 'per_report.json', cases)
    (dest / 'report.md').write_text(report_text(summary))
    audit = {'status': 'passed', 'checks': checks, 'joint_counts': joint_counts,
             'fresh_model_identity_files': fresh_identities,
             'teacher_model_identity_sha256': protocol['teacher_model_identity_sha256'],
             'protocol_sha256': protocol_hash, 'selection_sha256': protocol['selection_sha256'],
             'plan_sha256': protocol['plan_sha256'], 'rows_sha256': protocol['rows_sha256'],
             'source_score_hash_inventory_sha256': digest(source_hashes),
             'analyzer_sha256': sha(Path(__file__)),
             'output_sha256': {n: sha(dest / n) for n in ('summary.json', 'per_report.json', 'report.md')}}
    save(dest / 'independent_audit.json', audit)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--extension', type=Path)
    args = parser.parse_args()
    extension = args.extension or args.output / 'joint4b_validation_20261204'
    result = analyze(args.output, extension)
    print(json.dumps({'status': result['status'], 'reports': result['reports'],
                      'models': result['models']}, ensure_ascii=False, indent=2))
