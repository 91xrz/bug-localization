"""Independently audit and combine frozen Max-distillation scores for SWE2294.

No models are loaded and no checkpoint is selected. The three training-set
evaluations supplement six completed validation/test evaluations. Every paired
comparison uses the corresponding freshly evaluated original 0.6B model.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'results/max_margin_distillation/20261203_v1'
SPLITS = ('train', 'validation', 'test')
COUNTS = {'train': 600, 'validation': 400, 'test': 1294}
METRICS = ('Top1', 'Top5', 'Top10', 'MAP@10', 'MRR@10', 'Recall@10')
STAGES = ('Max', 'C')
IDENTITY = ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status', 'hard', 'gold')
COMMON_MANIFEST = ('config_sha256', 'evaluator_sha256', 'scorer_sha256', 'formula',
                   'head', 'chunk_max_tokens', 'joint_max_tokens')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def checked(path, expected):
    require(sha(path) == expected, 'Source checksum differs: ' + str(path))
    return read(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def close(actual, expected, context):
    require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and math.isfinite(actual) and abs(actual - expected) < 1e-12,
            'Numeric result differs: ' + context)


def metrics(order, gold):
    require(bool(gold) and len(gold) == len(set(gold)), 'Missing or duplicate gold files')
    require(len(order) == len(set(order)), 'Duplicate ranked file')
    hits = [rank for rank, path in enumerate(order[:10], 1) if path in set(gold)]
    return {'Top1': int(1 in hits), 'Top5': int(any(r <= 5 for r in hits)),
            'Top10': int(bool(hits)), 'MAP@10': sum(i / r for i, r in enumerate(hits, 1)) / len(gold),
            'MRR@10': 1 / hits[0] if hits else 0., 'Recall@10': len(hits) / len(gold)}


def validate_splits(rows_by_split, expected=None):
    expected = expected or COUNTS
    require(set(rows_by_split) == set(SPLITS), 'Missing dataset split')
    seen = {name: set() for name in ('id', 'position', 'dataset_row', 'identity')}
    group_split = {}
    for split in SPLITS:
        rows = rows_by_split[split]
        require(len(rows) == expected[split], 'Incorrect report count in ' + split)
        for row in rows:
            identity = tuple(row[k] for k in ('repository', 'issue_id', 'before_fix_sha'))
            for key, value in [('id', row['id']), ('position', row['position']),
                               ('dataset_row', row['dataset_row']), ('identity', identity)]:
                require(value not in seen[key], 'Duplicate or overlapping report ' + key)
                seen[key].add(value)
            if row.get('group_id'):
                previous = group_split.setdefault(row['group_id'], split)
                require(previous == split, 'Duplicate report group crosses splits')
    require(len(seen['id']) == sum(expected.values()), 'Full cohort count differs')
    return {'all': len(seen['id']), **{split: len(rows_by_split[split]) for split in SPLITS}}


def validate_manifests(manifests, rows_by_split, expected_fingerprints=None):
    """Enforce one exact numerical model across splits, common scorer/protocol."""
    reference = None
    fingerprints = {}
    for model, by_split in manifests.items():
        require(set(by_split) == set(SPLITS), 'Incomplete model splits: ' + model)
        fingerprints[model] = by_split['validation']['student_sha256']
        if expected_fingerprints:
            require(fingerprints[model] == expected_fingerprints[model], 'Locked model fingerprint differs: ' + model)
        for split, manifest in by_split.items():
            require(manifest['student_sha256'] == fingerprints[model], 'Student fingerprint changed across splits: ' + model)
            require(manifest['rows_sha256'] == digest(rows_by_split[split]), 'Manifest report inventory differs: ' + split)
            common = {key: manifest[key] for key in COMMON_MANIFEST}
            if reference is None:
                reference = common
            require(common == reference, 'Evaluator/model configuration differs across evaluations')
            require(manifest['formula'] == '.75z+.25u+4p' and manifest['head'] == 10
                    and manifest['chunk_max_tokens'] == 1536 and manifest['joint_max_tokens'] == 4096,
                    'Frozen raw scoring formula or token budgets changed')
    return fingerprints, reference


def packet_digests(inp):
    """Reconstruct canonical file packets independently of the evaluator."""
    grouped = {}
    for doc in inp['documents']:
        grouped.setdefault(doc['file_path'], []).append((doc['chunk_id'], doc['embedding_text']))
    packets = {}
    for path, items in grouped.items():
        items.sort()
        packet = {'file_path': path, 'chunk_ids': [chunk_id for chunk_id, _ in items],
                  'document': 'File: ' + path + '\n\n' + '\n\n'.join(
                      f'[Code fragment {i}]\n{text}' for i, (_, text) in enumerate(items, 1))}
        packets[path] = packet
    actual = {p['file_path']: p['document'] for p in inp['packets']}
    require(len(actual) == len(inp['packets']) and actual == {p: v['document'] for p, v in packets.items()},
            'Frozen joint packet text differs from selected chunks')
    return {p: hashlib.sha256(json.dumps({'query': inp['query'], 'packet': value},
                                        sort_keys=True).encode()).hexdigest()
            for p, value in packets.items()}


def audit_case(case, row, inp, manifest_sha, expected_packet_hashes=None):
    for key in IDENTITY:
        require(case[key] == row[key], 'Case/report identity differs: ' + key)
    for key in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status'):
        require(inp[key] == row[key], 'Input/report identity differs: ' + key)
    require(case['row_sha256'] == digest(row), 'Case row checksum differs')
    require(case['input_sha256'] == row['input_sha256'], 'Case input checksum differs')
    require(case['manifest_sha256'] == manifest_sha, 'Case manifest checksum differs')
    require(case['prior'] == row['prior'], 'Frozen prior differs')
    paths = row['paths']
    require(len(paths) == len(set(paths)), 'Duplicate candidate file')
    if row['status'] != 'ok':
        require(not paths and not inp['documents'] and not inp['packets'], 'Failed report has candidate inputs')
        require(not case['chunk_scores'] and not case['joint_scores'] and not case['max_scores'],
                'Failed report has model scores')
        orders = {'Max': [], 'C': []}
    else:
        require(set(paths) == set(row['prior']), 'Prior/candidate inventory differs')
        require(all(math.isfinite(v) for v in row['prior'].values()), 'Nonfinite prior')
        docs = {d['chunk_id']: d['file_path'] for d in inp['documents']}
        require(len(docs) == len(inp['documents']), 'Duplicate input chunk')
        chunks = {d['chunk_id']: d for d in case['chunk_scores']}
        require(len(chunks) == len(case['chunk_scores']) and set(chunks) == set(docs), 'Chunk score inventory differs')
        z = {}
        for chunk_id, scored in chunks.items():
            path = docs[chunk_id]
            require(scored['file_path'] == path and math.isfinite(scored['score']), 'Invalid scored chunk')
            z[path] = max(z.get(path, -math.inf), scored['score'])
        require(set(z) == set(paths), 'File Max inventory differs')
        require(case['max_scores'] == z, 'Stored file Max scores differ')
        # Python's stable sorting is the frozen AB tie-break for Max.
        maximum = sorted(paths, key=lambda p: -z[p])
        head = maximum[:10]
        joint = {v['file_path']: v for v in case['joint_scores']}
        require(len(joint) == len(case['joint_scores']) and set(joint) == set(head), 'Joint scores do not cover student head')
        hashes = expected_packet_hashes if expected_packet_hashes is not None else packet_digests(inp)
        for path, value in joint.items():
            require(math.isfinite(value['score']) and value['packet_sha256'] == hashes[path],
                    'Joint score or input packet checksum differs')
        combined = sorted(head, key=lambda p: -(.75 * z[p] + .25 * joint[p]['score'] + 4 * row['prior'][p]))
        orders = {'Max': maximum, 'C': combined + maximum[10:]}
    require(case['orders'] == orders, 'Recomputed Max/raw-C ranking differs')
    values = {stage: metrics(order, row['gold']) for stage, order in orders.items()}
    for stage in STAGES:
        require(set(case['metrics'][stage]) == set(METRICS), 'Unexpected saved metric fields')
        for name in METRICS:
            close(case['metrics'][stage][name], values[stage][name], stage + '/' + name)
    # Historical baseline_metrics are deliberately excluded from paired results.
    return {'metrics': values, 'orders': orders}


def cohort_summary(records, model_names):
    count = len(records)
    require('base' in model_names and len(model_names) == 3, 'Require base and two locked seeds')
    students = [m for m in model_names if m != 'base']
    models = {}
    for model in model_names:
        models[model] = {'methods': {
            stage: {metric: sum(r['models'][model]['metrics'][stage][metric] for r in records) / count
                    if count else None for metric in METRICS} for stage in STAGES},
            'top1_hits': {stage: sum(r['models'][model]['metrics'][stage]['Top1'] for r in records)
                         for stage in STAGES}}
    models['seed_mean'] = {'methods': {
        stage: {metric: statistics.mean(models[m]['methods'][stage][metric] for m in students)
                if count else None for metric in METRICS} for stage in STAGES},
        'top1_hits': {stage: statistics.mean(models[m]['top1_hits'][stage] for m in students)
                     for stage in STAGES},
        'interpretation': 'Arithmetic mean of two independently evaluated seeds; not an ensemble.'}
    paired = {}
    for model in students:
        paired[model] = {}
        for stage in STAGES:
            corrected = [r['id'] for r in records if r['models'][model]['metrics'][stage]['Top1'] >
                         r['models']['base']['metrics'][stage]['Top1']]
            regressed = [r['id'] for r in records if r['models'][model]['metrics'][stage]['Top1'] <
                         r['models']['base']['metrics'][stage]['Top1']]
            paired[model][stage] = {'corrected': len(corrected), 'regressed': len(regressed),
                                    'net': len(corrected) - len(regressed),
                                    'corrected_ids': corrected, 'regressed_ids': regressed,
                                    'deltas': {metric: models[model]['methods'][stage][metric] -
                                               models['base']['methods'][stage][metric]
                                               if count else None for metric in METRICS}}
    paired['seed_mean'] = {stage: {
        'corrected_mean': statistics.mean(paired[m][stage]['corrected'] for m in students),
        'regressed_mean': statistics.mean(paired[m][stage]['regressed'] for m in students),
        'net_mean': statistics.mean(paired[m][stage]['net'] for m in students),
        'deltas': {metric: models['seed_mean']['methods'][stage][metric] -
                   models['base']['methods'][stage][metric] if count else None for metric in METRICS}}
        for stage in STAGES}
    return {'reports': count, 'successful': sum(r['status'] == 'ok' for r in records),
            'upstream_failed': sum(r['status'] != 'ok' for r in records),
            'hard': sum(r['hard'] for r in records), 'ordinary': sum(not r['hard'] for r in records),
            'models': models, 'paired_vs_fresh_base': paired}


def verify_shared_joint(seen, scores):
    """Same report/file must keep the exact base-model u across student arms."""
    overlap = 0
    for value in scores:
        path = value['file_path']
        if path in seen:
            require(seen[path] == value['score'], 'Joint score changed across model arms: ' + path)
            overlap += 1
        else:
            seen[path] = value['score']
    return overlap


def validate_selection(output, extension_protocol, selection, protocol):
    require(extension_protocol['source_protocol_sha256'] == sha(output / 'protocol.json'), 'Extension source protocol differs')
    require(extension_protocol['selection_sha256'] == sha(output / 'selection_locked.json'), 'Locked selection changed')
    require(selection['protocol_sha256'] == sha(output / 'protocol.json'), 'Selection protocol differs')
    require(Path(extension_protocol['original_output']).resolve() == output.resolve(), 'Extension output identity differs')
    models = extension_protocol['models']
    selected = selection.get('best_student', selection['selected'])
    expected = {'base': {'train': 'full_base_train', 'validation': 'base_validation', 'test': 'base_test'}}
    require(len(selection['models']) == 2 and len({m['seed'] for m in selection['models']}) == 2,
            'Require both frozen student seeds')
    for model in selection['models']:
        name = f"seed{model['seed']}"
        expected[name] = {'train': f'full_{name}_train',
                          'validation': f"{model['trial']}_epoch{selected['epoch']}",
                          'test': f"test_{name}"}
        require(name in models, 'Locked seed missing from extension')
        require(models[name]['seed'] == model['seed'] and models[name]['adapter_sha256'] == model['adapter_sha256'],
                'Extension selected model differs')
        require(Path(models[name]['adapter_path']).resolve() == Path(model['adapter_path']).resolve(),
                'Extension adapter path differs from frozen selection')
        adapter = Path(model['adapter_path'])
        require(sha(adapter / 'adapter.safetensors') == model['adapter_sha256'], 'Selected adapter checksum differs')
        config = read(adapter / 'adapter_config.json')
        require(config['adapter_sha256'] == model['adapter_sha256'], 'Adapter metadata checksum differs')
        require(config['protocol_sha256'] == sha(adapter.parent / 'protocol.json'), 'Adapter trial protocol differs')
        trial = read(adapter.parent / 'protocol.json')
        require(trial['protocol_sha256'] == sha(output / 'protocol.json'), 'Trial belongs to another experiment')
        require(all(config['base_files_sha256'].get(k) == v for k, v in protocol['model_files_sha256'].items()),
                'Adapter base checkpoint differs')
    require(set(models) == set(expected), 'Unexpected model or omitted seed')
    require(models['base']['adapter_path'] is None and models['base']['adapter_sha256'] is None, 'Base has an adapter')
    for name, labels in expected.items():
        require(models[name]['labels'] == labels, 'Frozen evaluation labels differ: ' + name)
    return models


def report_text(summary):
    selected = summary['selection']
    lines = ['# Max分差蒸馏：SWE全量2294条', '',
             f"使用已经冻结的学习率{selected['learning_rate']:g}、第{selected['epoch']}轮与两个种子，仅补齐600条训练报告上的原始0.6B和两个已选学生评分；"
             '400条开发与1294条测试直接复用已完成的评分。没有追加训练或根据全量结果重新选模。', '',
             '全量含600条训练报告，不能作为泛化成绩；开发集参与过模型选择。测试集是历史已观察语料的新冻结划分，'
             '不是全新盲测或跨项目留出。两种子平均指指标算术平均，不是模型集成。', '',
             '| 范围 | 模型 | Max Top1 | 完整C Top1 | 完整C MAP@10 | Top10 |',
             '|---|---|---:|---:|---:|---:|']
    labels = {'all2294': '全量2294', 'train600': '训练600', 'validation400': '开发400',
              'test1294': '测试1294', 'validation_test1694': '开发＋测试1694'}
    for cohort, title in labels.items():
        for model, data in summary['cohorts'][cohort]['models'].items():
            name = {'base': '原始0.6B', 'seed_mean': '两种子平均'}.get(model, model)
            m = data['methods']
            lines.append(f"| {title} | {name} | {m['Max']['Top1']:.2%} | {m['C']['Top1']:.2%} | "
                         f"{m['C']['MAP@10']:.6f} | {m['C']['Top10']:.2%} |")
    lines += ['', '全量困难／普通报告：', '',
              '| 分组 | 数量 | 原始C Top1 | 蒸馏平均C Top1 | 原始C MAP@10 | 蒸馏平均C MAP@10 |',
              '|---|---:|---:|---:|---:|---:|']
    for key, name in [('hard', '困难'), ('ordinary', '普通')]:
        group = summary['cohorts']['all2294']['groups'][key]
        base, student = (group['models'][m]['methods']['C'] for m in ('base', 'seed_mean'))
        lines.append(f"| {name} | {group['reports']} | {base['Top1']:.2%} | {student['Top1']:.2%} | "
                     f"{base['MAP@10']:.6f} | {student['MAP@10']:.6f} |")
    lines += ['', '全量逐项目结果：', '',
              '| 项目 | 数量 | 原始C Top1 | 蒸馏平均C Top1 | 原始C MAP@10 | 蒸馏平均C MAP@10 |',
              '|---|---:|---:|---:|---:|---:|']
    for project, group in summary['cohorts']['all2294']['per_project'].items():
        base, student = (group['models'][m]['methods']['C'] for m in ('base', 'seed_mean'))
        lines.append(f"| {project} | {group['reports']} | {base['Top1']:.2%} | {student['Top1']:.2%} | "
                     f"{base['MAP@10']:.6f} | {student['MAP@10']:.6f} |")
    lines += ['', '首位纠正／破坏均与同一报告本轮重新评分的原始0.6B比较：', '',
              '| 范围 | 种子 | 纠正 | 破坏 | 净增 |', '|---|---|---:|---:|---:|']
    for cohort in ('all2294', 'test1294'):
        for model in summary['model_names']:
            if model == 'base':
                continue
            paired = summary['cohorts'][cohort]['paired_vs_fresh_base'][model]['C']
            lines.append(f"| {labels[cohort]} | {model} | {paired['corrected']} | {paired['regressed']} | {paired['net']:+d} |")
    lines += ['', '所有2294条均保留，唯一既有上游失败在三个模型中计零。Max和完整C均以全部金标文件数计算AP与召回率；'
              '各范围按报告数加权，未对600／400／1294三个范围直接取等权平均。', '',
              '独立审计重建每条报告的逐块Max、前十原始分数融合与排名指标，核对9组评价的模型指纹、'
              '输入／记录校验和及选定适配器。纠错统计没有读取旧baseline_metrics。'
              '完整分组与两个种子的逐项目指标见summary.json，逐报告排名与评分来源见per_report.json。', '']
    return '\n'.join(lines)


def analyze(output, extension):
    output, extension = Path(output).resolve(), Path(extension).resolve()
    original = read(output / 'protocol.json')
    extension_protocol = read(extension / 'protocol.json')
    selection = read(output / 'selection_locked.json')
    for protocol in (original, extension_protocol):
        for path, expected in protocol['files_sha256'].items():
            require(sha(Path(path)) == expected, 'Frozen dependency changed: ' + path)
    models = validate_selection(output, extension_protocol, selection, original)
    data_manifest = read(output / 'data_manifest.json')
    rows_by_split = {s: checked(output / 'data' / f'{s}.json', data_manifest['data_files'][s]['sha256']) for s in SPLITS}
    counts = validate_splits(rows_by_split)
    require(counts == extension_protocol['counts'], 'Extension cohort counts differ')
    rows = [r for split in SPLITS for r in rows_by_split[split]]
    require(sorted(r['position'] for r in rows) == list(range(1, 2295)), 'Full2294 positions incomplete')
    require(sum(r['status'] != 'ok' for r in rows) == 1, 'Original failure denominator changed')
    require({s: sum(r['hard'] for r in rows_by_split[s]) for s in SPLITS} ==
            {'train': 100, 'validation': 70, 'test': 228}, 'Frozen difficulty counts differ')
    manifests = {name: {s: read(output / 'evaluations' / model['labels'][s] / 'manifest.json') for s in SPLITS}
                 for name, model in models.items()}
    fingerprints, common = validate_manifests(manifests, rows_by_split,
                                              {name: model['student_sha256'] for name, model in models.items()})
    require(common['evaluator_sha256'] == sha(ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py') and
            common['scorer_sha256'] == sha(ROOT / 'src/bug_localization/reranking.py'), 'Evaluation code differs from frozen source')
    reranker = read(ROOT / 'configs/retrieval/reranker.json')
    require(common['config_sha256'] == digest({**reranker, **original['config']}), 'Evaluation config differs from original experiment')
    inputs, packet_hashes, records, shared_joint = {}, {}, {}, {}
    sources = {}
    for split in SPLITS:
        for row in rows_by_split[split]:
            pos = row['position']
            inp = checked(row['input_file'], row['input_sha256'])
            packet_hashes[pos] = packet_digests(inp) if row['status'] == 'ok' else {}
            # Keep only identities after validating full texts/packet hashes;
            # retaining all2294 source documents would waste substantial memory.
            inputs[pos] = {key: inp[key] for key in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status')}
            inputs[pos].update(documents=[{k: d[k] for k in ('chunk_id', 'file_path')} for d in inp['documents']], packets=[])
            shared_joint[pos] = {}
            records[pos] = {k: row[k] for k in IDENTITY}
            records[pos].update(split=split, input_file=row['input_file'], input_sha256=row['input_sha256'], models={})
    audited, manifest_checks, shared_joint_checks = 0, 0, 0
    for model, spec in models.items():
        for split in SPLITS:
            label = spec['labels'][split]
            folder = output / 'evaluations' / label
            manifest = manifests[model][split]
            require(manifest['label'] == label, 'Evaluation label identity differs')
            manifest_sha = digest(manifest)
            expected_names = {f"{r['position']:04d}.json" for r in rows_by_split[split]}
            require({p.name for p in (folder / 'cases').glob('*.json')} == expected_names, 'Evaluation case inventory differs: ' + label)
            summary = read(folder / 'summary.json')
            require(summary['manifest_sha256'] == manifest_sha and summary['student_sha256'] == fingerprints[model],
                    'Evaluation summary model identity differs')
            require(summary['reports'] == len(rows_by_split[split]), 'Incomplete evaluation denominator')
            for row in rows_by_split[split]:
                pos = row['position']
                casepath = folder / 'cases' / f'{pos:04d}.json'
                checksum = casepath.with_suffix('.sha256').read_text().strip()
                case = checked(casepath, checksum)
                result = audit_case(case, row, inputs[pos], manifest_sha, packet_hashes[pos])
                shared_joint_checks += verify_shared_joint(shared_joint[pos], case['joint_scores'])
                result.update(source_case=str(casepath), source_case_sha256=checksum, evaluation_label=label)
                records[pos]['models'][model] = result
                audited += 1
            # Independently recompute the saved aggregate, including empty groups.
            for group, subset in [('all', rows_by_split[split]),
                                  ('hard', [r for r in rows_by_split[split] if r['hard']]),
                                  ('ordinary', [r for r in rows_by_split[split] if not r['hard']])]:
                saved = summary if group == 'all' else summary['groups'][group]
                require(saved['reports'] == len(subset), 'Saved group denominator differs')
                for stage in STAGES:
                    for metric in METRICS:
                        expected = sum(records[r['position']]['models'][model]['metrics'][stage][metric] for r in subset) / len(subset)
                        close(saved['methods'][stage][metric], expected, label + '/' + group + '/' + stage + '/' + metric)
            sources[label] = {'model': model, 'split': split, 'reports': len(rows_by_split[split]),
                              'manifest_sha256': sha(folder / 'manifest.json'), 'summary_sha256': sha(folder / 'summary.json')}
            manifest_checks += 1
    records = [records[p] for p in sorted(records)]
    model_names = ['base'] + sorted(m for m in models if m != 'base')
    cohorts = {}
    for name, splits in [('all2294', set(SPLITS)), ('train600', {'train'}),
                         ('validation400', {'validation'}), ('test1294', {'test'}),
                         ('validation_test1694', {'validation', 'test'})]:
        subset = [r for r in records if r['split'] in splits]
        cohorts[name] = {**cohort_summary(subset, model_names),
                         'groups': {kind: cohort_summary([r for r in subset if bool(r['hard']) == flag], model_names)
                                    for kind, flag in [('hard', True), ('ordinary', False)]},
                         'per_project': {repo: cohort_summary([r for r in subset if r['repository'] == repo], model_names)
                                         for repo in sorted({r['repository'] for r in subset})}}
    summary = {'status': 'completed', 'created_unix': time.time(), 'counts': counts,
               'model_names': model_names, 'models': models, 'model_fingerprints': fingerprints,
               'selection_sha256': sha(output / 'selection_locked.json'), 'selection': selection['selected'],
               'cohorts': cohorts, 'sources': sources,
               'scope': 'All2294 contains600 training reports; validation was used for selection. '
                        'These are previously observed data under a frozen within-project report split, not a new blind test. '
                        'Seed means are arithmetic means, not an ensemble. No new training or checkpoint selection.',
               'paired_baseline': 'Merged fresh base train/validation/test cases; historical baseline_metrics ignored.'}
    dest = extension / 'analysis'
    save(dest / 'per_report.json', records)
    save(dest / 'summary.json', summary)
    (dest / 'report.md').write_text(report_text(summary))
    audit = {'status': 'passed', 'reports': len(records), 'model_report_checks': audited,
             'stage_report_checks': audited * 2, 'evaluation_manifest_checks': manifest_checks,
             'shared_joint_score_checks': shared_joint_checks,
             'upstream_failed_reports': 1, 'model_fingerprints': fingerprints,
             'model_configuration': common, 'source_evaluations': sources,
             'original_protocol_sha256': sha(output / 'protocol.json'),
             'extension_protocol_sha256': sha(extension / 'protocol.json'),
             'selection_sha256': sha(output / 'selection_locked.json'),
             'analyzer_sha256': sha(Path(__file__)),
             'checks': ['disjoint exact full report inventory and duplicate groups',
                        'unchanged frozen selection and adapter checksums',
                        'one model fingerprint across all three splits',
                        'common evaluator/scorer/configuration hashes',
                        'each input, case, row and manifest checksum',
                        'independent chunk Max, AB tie-break, new head10 raw fusion and unchanged tail',
                        'joint input packet reconstruction and checksums',
                        'exact same joint score for each overlapping report/file across all three model arms',
                        'AP denominator uses all gold; existing upstream failure remains zero',
                        'paired transitions against the corresponding fresh base cases',
                        'report-weighted aggregation and two-seed metric means without ensembling'],
             'output_sha256': {n: sha(dest / n) for n in ('summary.json', 'per_report.json', 'report.md')}}
    save(dest / 'independent_audit.json', audit)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--extension', type=Path)
    args = parser.parse_args()
    extension = args.extension or args.output / 'full_evaluation_20261204'
    summary = analyze(args.output, extension)
    print(json.dumps({'status': summary['status'], 'counts': summary['counts'],
                      'full_methods': {m: r['methods'] for m, r in summary['cohorts']['all2294']['models'].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
