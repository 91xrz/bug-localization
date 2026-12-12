"""Archive the selected two-stage students, controls, evidence and predictions.

Build an independent, portable snapshot. No training, selection, or inference is
performed here. The only missing predictions are produced by the separate
complete_joint_freeze_predictions entrypoint before this command is run.
"""
import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis'), str(ROOT / 'scripts/experiments')]
from analyze_max_margin_full import audit_case as audit_max, digest, metrics, packet_digests, sha, validate_splits
from evaluate_joint_margin_distillation import audit_case as audit_joint, load_row

MAX = ROOT / 'results/max_margin_distillation/20261203_v1'
JOINT = ROOT / 'results/joint_margin_distillation/20261204_v1'
CORR = JOINT / 'selection_correction_20261204'
COMPLETION = JOINT / 'freeze_completion_20261204'
DEFAULT = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1'
SEEDS = [20261203, 20261204]
SPLITS = ('train', 'validation', 'test')
METRICS = ('Top1', 'Top5', 'Top10', 'MAP@10', 'MRR@10', 'Recall@10')


def read(path):
    return json.loads(Path(path).read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Archive:
    def __init__(self, out):
        self.out = out
        self.sources = {}

    def copy(self, source, relative, expected=None):
        source = Path(source).resolve()
        actual = sha(source)
        require(expected is None or actual == expected, 'Source checksum mismatch: ' + str(source))
        target = self.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), 'Refusing duplicate archive destination: ' + str(relative))
        shutil.copyfile(source, target)
        require(sha(target) == actual, 'Copy checksum mismatch: ' + str(relative))
        self.sources[str(relative)] = {'source': str(source), 'sha256': actual}
        return target

    def save(self, relative, value):
        save(self.out / relative, value)


def aggregate(cases):
    return {stage: {metric: statistics.mean(c['metrics'][stage][metric] for c in cases)
                    for metric in METRICS} for stage in ('Max', 'C')}


def case_source(variant, split, seed=None):
    if variant == 'original_0p6b':
        label = {'train': 'full_base_train', 'validation': 'base_validation', 'test': 'base_test'}[split]
        return MAX / 'evaluations' / label
    if variant == 'max_only':
        label = {'train': f'full_seed{seed}_train', 'validation': f'seed{seed}_lr5e-05_epoch3',
                 'test': f'test_seed{seed}'}[split]
        return MAX / 'evaluations' / label
    return {'train': COMPLETION / 'evaluations' / f'train_seed{seed}',
            'validation': JOINT / 'evaluations' / f'seed{seed}_lr5e-05_epoch2',
            'test': CORR / 'evaluations' / f'test_seed{seed}'}[split]


def build(out):
    require(not out.exists(), 'Choose a new archive directory; existing snapshots are never overwritten')
    require(read(CORR / 'status.json')['stage'] == 'completed', 'Corrected test evaluation is incomplete')
    for seed in SEEDS:
        require((COMPLETION / 'evaluations' / f'train_seed{seed}/summary.json').exists(),
                'Complete the selected joint model train predictions first')
    rows = {split: read(MAX / 'data' / (split + '.json')) for split in SPLITS}
    counts = validate_splits(rows)
    selections = {'max': read(MAX / 'selection_locked.json'), 'joint': read(CORR / 'selection_locked.json')}
    for stage, epoch in [('max', 3), ('joint', 2)]:
        choice = selections[stage]['selected']
        require(choice['epoch'] == epoch and choice['learning_rate'] == 5e-5, 'Unexpected frozen selection')
        require([m['seed'] for m in selections[stage]['models']] == SEEDS, 'Unexpected selected seed inventory')
    out.mkdir(parents=True)
    arc = Archive(out)
    print('Copying models and inference contract', flush=True)
    base = ROOT / 'models/Qwen3-Reranker-0.6B'
    base_identity = read(JOINT / 'protocol.json')['model_files_sha256']
    max_base_identity = read(MAX / 'protocol.json')['model_files_sha256']
    require(all(base_identity.get(k) == v for k, v in max_base_identity.items()), 'Base models differ')
    for p in sorted(base.rglob('*')):
        rel = p.relative_to(base)
        if p.is_file() and not any(part.startswith('.') for part in rel.parts):
            arc.copy(p, Path('models/Qwen3-Reranker-0.6B') / rel, base_identity.get(str(rel)))
    model_records = {}
    for stage in ('max', 'joint'):
        model_records[stage] = {}
        for model in selections[stage]['models']:
            seed, source = model['seed'], Path(model['adapter_path'])
            cfg = read(source / 'adapter_config.json')
            require(cfg['base_files_sha256'] == base_identity and cfg['adapter_sha256'] == model['adapter_sha256'],
                    'Adapter/base identity mismatch')
            dest = Path('models') / stage / f'seed{seed}'
            arc.copy(source / 'adapter.safetensors', dest / 'adapter.safetensors', model['adapter_sha256'])
            arc.copy(source / 'adapter_config.json', dest / 'adapter_config.json')
            arc.copy(source.parent / 'protocol.json', dest / 'training_protocol.json', cfg['protocol_sha256'])
            model_records[stage][str(seed)] = {**model, 'adapter_path': str(dest),
                                             'epoch': selections[stage]['selected']['epoch'], 'learning_rate': 5e-5}
    config = {'schema_version': 1, 'id': out.name, 'default_variant': 'full_distilled', 'seeds': SEEDS,
              'seed_policy': 'Run both paired seeds and report their metric mean; no ensemble or test-best seed.',
              'model_path': 'models/Qwen3-Reranker-0.6B', 'reranker': read(ROOT / 'configs/retrieval/reranker.json'),
              'chunk_max_tokens': 1536, 'joint_max_tokens': 4096, 'chunk_batch_size': 16, 'joint_batch_size': 8,
              'head': 10, 'packet_weight': .25, 'prior_weight': 4.,
              'original_joint_cache': 'original_joint_cache/index.json',
              'joint_cache_policy': 'match exact prepared input and packet; original joint only; infer missing',
              'variants': {'original_0p6b': {'max_adapter': None, 'joint_adapter': None},
                           'max_only': {'max_adapter': 'models/max/seed{seed}', 'joint_adapter': None},
                           'full_distilled': {'max_adapter': 'models/max/seed{seed}',
                                              'joint_adapter': 'models/joint/seed{seed}'}},
              'chunk_selection': 'AB top50 files; per file take first A top_chunk_ids entry then B entries in order, deduplicate, at most3. Frozen documents retain actual evidence.',
              'joint_document': 'Same selected chunks once each, sorted by chunk_id; File: path then [Code fragment n] and embedding_text, as evidence_packets.file_packets.',
              'score': 'Raw logit(yes)-logit(no); z(file)=maximum of selected chunk scores.',
              'fusion': '.75*z + .25*u + 4*p on Max top10 only; concatenate unchanged Max tail.',
              'tie_break': 'Stable: Max ties keep AB order; fusion ties keep Max order.',
              'prior': '.5*N(A)+.5*N(B)+.5*E; N clips anchored top1/top50 scores to[0,1], degenerate denominator gives0; use frozen per-file prior values.',
              'input_policy': 'Original report query; official PREFIX+body+SUFFIX tokenization, left padding, no truncation; over-budget is an error. BF16/SDPA/use_cache=False on CUDA.',
              'adapter_loading': 'Custom c_lora_qv_v1, ShardedLocalReranker + train_c_lora.load_adapter; independent base copies for Max and joint, never stack.',
              'upstream_scope': 'Prepared AB candidates/code evidence are included. This runner performs C reranking; it does not regenerate hypotheses or retrieve new repositories.'}
    arc.save('inference.json', config)
    arc.save('models/selected.json', model_records)
    print('Copying frozen report inputs and disjoint splits', flush=True)
    inputs, hashes = {}, {}
    for split, split_rows in rows.items():
        exported = []
        for row in split_rows:
            position = row['position']
            input_path = Path('inputs') / f'{position:04d}.json'
            arc.copy(row['input_file'], input_path, row['input_sha256'])
            inp = read(out / input_path)
            inputs[position] = inp
            hashes[position] = packet_digests(inp) if row['status'] == 'ok' else {}
            arc.save(Path('priors') / f'{position:04d}.json', row['prior'])
            exported.append({k: row[k] for k in ('id', 'position', 'dataset_row', 'repository', 'issue_id',
                'before_fix_sha', 'status', 'hard', 'gold', 'group_id', 'body_normalized_sha256', 'query_normalized_sha256')})
            exported[-1].update(split=split, input_file=str(input_path), input_sha256=row['input_sha256'],
                prior_file=f'priors/{position:04d}.json', prior_sha256=sha(out / f'priors/{position:04d}.json'))
        arc.save(Path('splits') / (split + '.json'), exported)
    summaries, inventory, fingerprints, original_cache = {}, [], {}, {}
    expected_fp = {'original_0p6b': read(case_source('original_0p6b', 'validation') / 'manifest.json')['student_sha256']}
    for seed in SEEDS:
        expected_fp[f'max_only/seed{seed}'] = next(m for m in selections['joint']['models'] if m['seed'] == seed)['fixed_max_student_sha256']
        expected_fp[f'full_distilled/seed{seed}'] = next(m for m in selections['joint']['models'] if m['seed'] == seed)['joint_student_sha256']
    for variant in ('original_0p6b', 'max_only', 'full_distilled'):
        for seed in ([None] if variant == 'original_0p6b' else SEEDS):
            key = variant if seed is None else f'{variant}/seed{seed}'
            summaries[key] = {}
            for split in SPLITS:
                source = case_source(variant, split, seed)
                dest = Path('predictions') / key / split
                manifest = read(source / 'manifest.json')
                source_rows = read(JOINT / 'data' / f'seed{seed}' / (split + '.json')) if variant == 'full_distilled' else rows[split]
                require([r['id'] for r in source_rows] == [r['id'] for r in rows[split]], 'Model/split identity mismatch')
                require(all(all(left[k] == right[k] for k in ('position', 'dataset_row', 'repository', 'issue_id',
                    'before_fix_sha', 'status', 'gold', 'input_sha256', 'prior'))
                    for left, right in zip(source_rows, rows[split], strict=True)), 'Model/split content mismatch')
                require(manifest['rows_sha256'] == digest(source_rows), 'Prediction/split hash mismatch')
                require(manifest['student_sha256'] == expected_fp[key], 'Prediction is from the wrong checkpoint')
                fingerprints[key] = expected_fp[key]
                if variant == 'full_distilled':
                    require(manifest['fixed_max_student_sha256'] == expected_fp[f'max_only/seed{seed}'], 'Mixed Max seed')
                for name in ('manifest.json', 'summary.json'):
                    arc.copy(source / name, dest / name)
                if (source / 'started.json').exists():
                    arc.copy(source / 'started.json', dest / 'started.json')
                if (source / 'selected_model.json').exists():
                    arc.copy(source / 'selected_model.json', dest / 'selected_model.json')
                cases = []
                require({p.stem for p in (source / 'cases').glob('*.json')} == {f"{r['position']:04d}" for r in source_rows},
                        'Incomplete or extra prediction inventory')
                for row in source_rows:
                    position = row['position']
                    name = f'{position:04d}.json'
                    case_path = source / 'cases' / name
                    checksum = case_path.with_suffix('.sha256').read_text().strip()
                    arc.copy(case_path, dest / 'cases' / name, checksum)
                    arc.copy(case_path.with_suffix('.sha256'), dest / 'cases' / name.replace('.json', '.sha256'))
                    case = read(out / dest / 'cases' / name)
                    if variant == 'full_distilled':
                        inp, packets = load_row(row, seed)
                        audit_joint(case, row, digest(manifest), packets, inp.get('query', ''))
                        max_case = read(out / f'predictions/max_only/seed{seed}/{split}/cases/{name}')
                        require(case['orders']['Max'] == max_case['orders']['Max'] and case['max_scores'] == max_case['max_scores'],
                                'Full model changed fixed Max')
                    else:
                        audit_max(case, row, inputs[position], digest(manifest), hashes[position])
                        cache = original_cache.setdefault(position, {
                            'input_content_sha256': digest(inputs[position]), 'input_file_sha256': row['input_sha256'],
                            'scores': {}, 'source_predictions': []})
                        cache['source_predictions'].append(str(dest / 'cases' / name))
                        for value in case['joint_scores']:
                            path = value['file_path']
                            previous = cache['scores'].get(path)
                            require(previous is None or (previous['score'], previous['packet_sha256']) ==
                                    (value['score'], value['packet_sha256']), 'Conflicting original joint cache values')
                            cache['scores'].setdefault(path, value)
                    for stage in ('Max', 'C'):
                        measured = metrics(case['orders'][stage], row['gold'])
                        require(all(abs(measured[k] - case['metrics'][stage][k]) < 1e-12 for k in METRICS), 'Metric mismatch')
                    cases.append(case)
                measured = aggregate(cases)
                summary = read(source / 'summary.json')
                require(summary['reports'] == len(cases), 'Summary denominator mismatch')
                require(all(abs(measured[stage][k] - summary['methods'][stage][k]) < 1e-12
                            for stage in ('Max', 'C') for k in METRICS), 'Summary metric mismatch')
                summaries[key][split] = {'reports': len(cases), 'methods': measured}
                inventory.append({'variant': variant, 'seed': seed, 'split': split, 'reports': len(cases),
                    'directory': str(dest), 'student_sha256': expected_fp[key],
                    'chunk_scores_source': str(dest) if variant != 'full_distilled' else f'predictions/max_only/seed{seed}/{split}'})
                print(f'Archived and audited {key}/{split}: {len(cases)}', flush=True)
    require(sum(v['reports'] for v in inventory) == 11470, 'Unexpected total model-report count')
    arc.save('predictions/index.json', inventory)
    cache_index = {}
    for position, value in sorted(original_cache.items()):
        path = f'original_joint_cache/cases/{position:04d}.json'
        arc.save(path, value)
        require(value['input_content_sha256'] not in cache_index, 'Duplicate input cache key')
        cache_index[value['input_content_sha256']] = path
    arc.save('original_joint_cache/index.json', {'schema_version': 1, 'base_files_sha256': base_identity,
        'instruction': config['reranker']['instruction'], 'joint_max_tokens': 4096, 'entries': cache_index,
        'policy': config['joint_cache_policy'],
        'provenance': 'Merged byte-preserved original0.6B and max_only prediction scores; every overlapping packet must have the identical raw score. This preserves the original experiment historical-cache reuse policy.'})
    print('Copying training provenance and portable code', flush=True)
    for label, source in [('max', MAX), ('joint', JOINT), ('joint_corrected', CORR), ('train_completion', COMPLETION)]:
        for name in ('protocol.json', 'selection_locked.json', 'correction_protocol.json', 'completion_protocol.json', 'completion_audit.json',
                     'data_manifest.json', 'source_hashes.json', 'data_preparation_audit.json', 'teacher_protocol.json',
                     'teacher_plan.json', 'teacher_status.json', 'status.json'):
            if (source / name).is_file():
                arc.copy(source / name, Path('provenance') / label / name)
        if label in ('max', 'joint'):
            for p in sorted((source / 'data').rglob('*.json')):
                arc.copy(p, Path('provenance') / label / 'data' / p.relative_to(source / 'data'))
        for name in ('report.md', 'summary.json', 'final_report.json', 'independent_audit.json'):
            if (source / 'analysis' / name).is_file():
                arc.copy(source / 'analysis' / name, Path('provenance') / label / 'analysis' / name)
    for folder in ('src', 'scripts'):
        for p in sorted((ROOT / folder).rglob('*.py')):
            if '__pycache__' not in p.parts:
                arc.copy(p, Path('code') / p.relative_to(ROOT))
    for name in ('configs/retrieval/reranker.json', 'configs/baselines/ab_structure_v1.json',
                 'configs/experiments/max_margin_distillation_20261203.json',
                 'configs/experiments/joint_margin_distillation_20261204.json'):
        arc.copy(ROOT / name, Path('code') / name)
    packages = sorted((d.metadata['Name'], d.version) for d in metadata.distributions() if d.metadata['Name'])
    arc.save('environment/packages.json', {'python': sys.version, 'platform': platform.platform(), 'packages': dict(packages)})
    (out / 'environment/requirements.freeze.txt').write_text(''.join(f'{name}=={version}\n' for name, version in packages))
    comparison = {'scope': 'Same600/400/1294 report split; trained variants use both seeds, never an ensemble.',
                  'models': summaries, 'counts': counts, 'averages': {}, 'total_test_gain': {}}
    for variant in ('max_only', 'full_distilled'):
        comparison['averages'][variant] = {split: {stage: {k: statistics.mean(
            summaries[f'{variant}/seed{seed}'][split]['methods'][stage][k] for seed in SEEDS)
            for k in METRICS} for stage in ('Max', 'C')} for split in SPLITS}
    original = summaries['original_0p6b']['test']['methods']['C']
    maximum = comparison['averages']['max_only']['test']['C']
    full = comparison['averages']['full_distilled']['test']['C']
    comparison['total_test_gain'] = {k: full[k] - original[k] for k in METRICS}
    arc.save('comparison.json', comparison)
    lines = ['# 冻结模型的同一测试集对照', '', '1,294条报告，保留原有失败计零；训练模型报告两种子平均，不是集成。', '',
             '| 指标 | 原始0.6B | 仅Max蒸馏 | 完整蒸馏 | 总变化 |', '|---|---:|---:|---:|---:|']
    for k in METRICS:
        if k.startswith('Top') or k.startswith('Recall'):
            lines.append(f'| {k} | {original[k]:.3%} | {maximum[k]:.3%} | {full[k]:.3%} | {(full[k]-original[k])*100:+.3f}个百分点 |')
        else:
            lines.append(f'| {k} | {original[k]:.6f} | {maximum[k]:.6f} | {full[k]:.6f} | {full[k]-original[k]:+.6f} |')
    lines += ['', '训练集补全仅用于归档，不参与选模或报告泛化收益。开发集、训练集的全部指标见comparison.json。',
              '联合模型使用修正后的开发选模结果：lr5e-5 epoch2。原始选择和修正说明均保存在provenance。']
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    (out / 'README.md').write_text('''# 完整蒸馏0.6B冻结包

后续实验统一从full_distilled起步；original_0p6b和max_only是两个固定对照。
保留20261203、20261204两个随机种子，分别配对Max与联合适配器；按两种子平均评估，不选测试最好种子、不集成。
Max固定lr5e-5 epoch3；联合固定lr5e-5 epoch2，采用修正后的开发集并列选择规则。

- models/：原始基础模型及tokenizer的独立副本、Max/联合四份适配器及各自训练协议。
- inference.json：输入长度、选块、联合文档、融合、并列规则和三个模型组合。
- splits/：600训练、400开发、1294测试的便携清单；inputs/和priors/保存实际报告/代码输入和先验。
- predictions/index.json：三种组合、全部split、双种子预测索引，共11470条模型-报告记录。完整蒸馏的逐块分数通过同seed的max_only路径关联。
- original_joint_cache/：两个旧对照原本复用的联合原始分。按完整输入、代码包、基础模型和提示身份命中才复用，缺失项由原始模型推理；完整蒸馏联合项始终使用学生真实推理。输出区分reused/fresh。
- provenance/：原始训练行、文件对、教师监督、协议、选择锁、结果和修正记录。历史绝对路径仅用于溯源，推理/核验使用包内相对路径。
- code/、environment/：代码快照和实际安装环境。此包提供C阶段推理；新数据需要另行生成符合规则的AB候选及代码输入。
- comparison.json/.md：三个组合的对照结果。只有test用于本次泛化对比，训练预测补全仅用于存档。
- manifest.json：包内每个文件的SHA256和大小；包外注册文件固定manifest摘要。

核验：python <本包>/code/scripts/experiments/run_frozen_distilled_baseline.py --bundle <本包> --verify-only

推理示例：python <本包>/code/scripts/experiments/run_frozen_distilled_baseline.py --bundle <本包> --variant full_distilled --seed 20261203 --input-json <本包>/inputs/0001.json --prior-json <本包>/priors/0001.json --output <新输出文件>

把variant改为original_0p6b或max_only可运行对照。适配器是自定义c_lora_qv_v1而非PEFT；两个阶段分别加载独立基础模型，禁止叠加适配器。输入预算含提示，超限报错，不默默截断。
旧对照正式成绩包含历史联合分数缓存；历史评分与当前头部评分的batch成员及padding不同，直接重算可出现数值差异。--fresh-joint可显式跳过缓存做诊断，此时属于重新推理对照，不能默认为逐比特复现旧成绩。
后续修改适配器、输入或规则必须另建版本和输出目录；不覆盖这个包。全部权重、输入与预测均为独立文件，没有软链或硬链依赖旧目录。
''')
    arc.save('provenance/source_inventory.json', arc.sources)
    arc.save('archive_validation.json', {'status': 'passed', 'created_unix': time.time(), 'counts': counts,
        'model_report_predictions': 11470, 'prediction_groups': len(inventory), 'model_fingerprints': fingerprints,
        'checks': ['disjoint splits and report groups', 'input and prediction source checksums',
                   'same selected checkpoint across splits', 'independent raw-score fusion and metrics',
                   'fixed Max head/tail identity in full model', 'all failures included', 'independent file copies']})
    files = {str(p.relative_to(out)): {'sha256': sha(p), 'size': p.stat().st_size}
             for p in sorted(out.rglob('*')) if p.is_file()}
    arc.save('manifest.json', {'schema_version': 1, 'id': out.name, 'created_unix': time.time(), 'files': files})
    print(json.dumps({'output': str(out), 'manifest_sha256': sha(out / 'manifest.json'),
                      'files': len(files), 'bytes': sum(v['size'] for v in files.values())}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    build(args.output.resolve())
