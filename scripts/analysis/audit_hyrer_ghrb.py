"""Independently audit prepared evidence and single-seed HyRER GHRB predictions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/multidata_coefficients/20261124_v1'
BUNDLE = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1'
SEEDS = (20261203, 20261204)
CONTEXT_BUDGET = 6144
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def frozen_json_digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False,
                     separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def legacy_fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_packets(documents):
    grouped = {}
    for doc in documents:
        grouped.setdefault(doc['file_path'], []).append((doc['chunk_id'], doc['embedding_text']))
    packets = []
    for path in sorted(grouped):
        items = sorted(grouped[path])
        packets.append({'file_path': path, 'chunk_ids': [item[0] for item in items],
                        'document': 'File: ' + path + '\n\n' + '\n\n'.join(
                            f'[Code fragment {index}]\n{text}'
                            for index, (_chunk_id, text) in enumerate(items, 1))})
    return packets


def load_rebuild_dependencies():
    sys.path.insert(0, str(ROOT / 'scripts/retrieval'))
    sys.path.insert(0, str(ROOT / 'src'))
    from run_current_baseline import load_current, rank_fixed
    from bug_localization.lightweight_hypothesis import normalize
    return load_current, rank_fixed, normalize


def rebuild_input(row, source_input, baseline_config, rank_fixed, normalize):
    identity = {key: row[key] for key in ('position', 'dataset_row', 'repository',
                                           'issue_id', 'before_fix_sha')}
    identity['id'] = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
    if source_input['status'] != 'ok':
        require(source_input['status'] == 'failed', 'Unknown upstream GHRB status')
        return {'status': 'failed', 'query': '', 'new_order': [], 'documents': [],
                'packets': [], **identity}, {}
    order = rank_fixed(source_input, baseline_config)
    require(0 < len(order) <= 50 and len(order) == len(set(order)),
            'Rebuilt AB candidate inventory is invalid')
    ids = source_input['ids']
    lookup = {item['chunk_id']: item for item in source_input['documents']}
    require(len(lookup) == len(source_input['documents']), 'Duplicate source chunk identity')
    documents = []
    for path in order:
        chosen = ids.get(path)
        require(isinstance(chosen, list) and 1 <= len(chosen) <= 3,
                'Expected one to three frozen evidence chunks per AB candidate')
        for chunk_id in chosen:
            doc = lookup.get(chunk_id)
            require(doc is not None and doc['file_path'] == path,
                    'Selected source chunk is missing or has the wrong path')
            documents.append({key: doc[key] for key in ('chunk_id', 'file_path', 'embedding_text')})
    a, b = normalize(source_input['a']), normalize(source_input['b'])
    prior = {path: .5 * a[path] + .5 * b[path] + .5 * source_input['anchor'][path]
             for path in order}
    require(all(0 <= score <= 1.5 for score in prior.values()), 'Invalid C prior range')
    return {'status': 'ok', 'query': row['body'], 'new_order': order,
            'documents': documents, 'packets': canonical_packets(documents), **identity}, prior


def audit_context(cases, expected_preflight):
    from transformers import AutoTokenizer

    config = read(BUNDLE / 'inference.json')
    tokenizer = AutoTokenizer.from_pretrained(BUNDLE / config['model_path'],
                                               local_files_only=True,
                                               trust_remote_code=False)
    prefix = tokenizer.encode('<|im_start|>system\nJudge whether the Document meets the requirements '
                              'based on the Query and the Instruct provided. Note that the answer can '
                              'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n',
                              add_special_tokens=False)
    suffix = tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                              add_special_tokens=False)
    instruction = config['reranker']['instruction']
    result = []
    for item, inp in cases:
        if inp['status'] != 'ok':
            result.append({'position': item['position'], 'status': 'failed',
                           'chunk_documents': 0, 'joint_packets': 0,
                           'max_chunk_tokens': 0, 'max_joint_tokens': 0,
                           'chunk_inputs_over_1536': 0, 'joint_inputs_over_4096': 0})
            continue
        def token_count(document):
            text = f'<Instruct>: {instruction}\n<Query>: {inp["query"]}\n<Document>: {document}'
            return len(prefix) + len(tokenizer(text, add_special_tokens=False,
                                                truncation=False)['input_ids']) + len(suffix)
        chunks = [token_count(doc['embedding_text']) for doc in inp['documents']]
        packets = [token_count(packet['document']) for packet in inp['packets']]
        result.append({'position': item['position'], 'status': 'ok',
                       'chunk_documents': len(chunks), 'joint_packets': len(packets),
                       'max_chunk_tokens': max(chunks, default=0),
                       'max_joint_tokens': max(packets, default=0),
                       'chunk_inputs_over_1536': sum(value > 1536 for value in chunks),
                       'joint_inputs_over_4096': sum(value > 4096 for value in packets)})
    expected_rows = expected_preflight.get('per_report')
    require(result == expected_rows, 'Independent prompt-token preflight differs')
    chunk_max = max((item['max_chunk_tokens'] for item in result), default=0)
    joint_max = max((item['max_joint_tokens'] for item in result), default=0)
    require(max(chunk_max, joint_max) <= CONTEXT_BUDGET, 'Prepared GHRB prompt exceeds 6144 tokens')
    return {'reports': len(result), 'max_chunk_tokens': chunk_max,
            'max_joint_tokens': joint_max,
            'over_1536_chunk_inputs': sum(item['chunk_inputs_over_1536'] for item in result),
            'over_4096_joint_inputs': sum(item['joint_inputs_over_4096'] for item in result)}


def case_metrics(order, gold):
    gold = set(gold)
    if not gold:
        raise ValueError('GHRB report has no repair labels')
    top = list(dict.fromkeys(order))[:10]
    ranks = [index for index, path in enumerate(top, 1) if path in gold]
    return {'MAP@10': sum(index / rank for index, rank in enumerate(ranks, 1)) / len(gold),
            'MRR@10': 1 / ranks[0] if ranks else 0.0,
            'Top1': int(1 in ranks), 'Top5': int(any(rank <= 5 for rank in ranks)),
            'Top10': int(bool(ranks)), 'Recall@10': len(ranks) / len(gold)}


def aggregate(records):
    return {key: statistics.mean(record['metrics'][key] for record in records)
            for key in METRICS}


def audit_prediction(record, item, inp, prior, seed, pipeline_model, budget, gold_files):
    require(record['seed'] == seed and record['variant'] == 'full_distilled',
            'Prediction seed or variant mismatch')
    for key in ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'id'):
        require(record.get(key) == inp[key], 'Prediction report identity mismatch: ' + key)
    require(record['input_content_sha256'] == frozen_json_digest(inp) and
            record['prior_content_sha256'] == frozen_json_digest(prior),
            'Prediction input hashes differ')
    require(record['input_file_sha256'] == item['input_sha256'] and
            record['prior_file_sha256'] == item['prior_sha256'],
            'Prediction is linked to different prepared files')
    require(record.get('runtime_context_tokens') == CONTEXT_BUDGET and
            record.get('runtime_batch_size') == 4, 'GHRB context adaptation settings differ')
    require(record['model_files_sha256'] == pipeline_model['model_files_sha256'] and
            record['adapter_sha256'] == pipeline_model['adapter_sha256'],
            'Prediction model or adapter identity differs')
    require(record['status'] == inp['status'], 'Prediction and input status differ')
    require(record['prior'] == prior and record['fresh_joint_requested'] is True,
            'Prediction retained a different prior or reused scores')
    if inp['status'] != 'ok':
        require(not record['chunk_scores'] and not record['joint_scores'] and
                not record['orders']['Max'] and not record['orders']['C'],
                'Failed upstream report unexpectedly has predictions')
        return {'status': 'failed', 'metrics': {key: 0.0 for key in METRICS},
                'max_metrics': {key: 0.0 for key in METRICS},
                'ranking': [], 'max_ranking': [], 'missing_gold': sorted(set(gold_files))}
    docs = inp['documents']
    scored = record['chunk_scores']
    require(len(scored) == len(docs), 'Max chunk-score count differs from frozen evidence')
    require([(value['chunk_id'], value['file_path']) for value in scored] ==
            [(doc['chunk_id'], doc['file_path']) for doc in docs],
            'Max score evidence order or identity differs')
    require(all(math.isfinite(value['score']) and 0 < value['input_tokens'] <= budget
                for value in scored), 'Invalid Max score or token count')
    maximum = {}
    for value in scored:
        maximum[value['file_path']] = max(maximum.get(value['file_path'], -math.inf), value['score'])
    require(set(maximum) == set(inp['new_order']) and record['max_scores'] == maximum,
            'Max file aggregation differs')
    base_order = sorted(inp['new_order'], key=lambda path: -maximum[path])
    require(record['orders']['Max'] == base_order, 'Max ranking or stable tie order differs')
    head = base_order[:10]
    joint_scores = record['joint_scores']
    require([value['file_path'] for value in joint_scores] == head,
            'Joint scores must freshly cover the Max head ten in rank order')
    packets = {packet['file_path']: packet for packet in inp['packets']}
    require(all(value['packet_sha256'] == legacy_fingerprint(
        {'query': inp['query'], 'packet': packets[value['file_path']]}) for value in joint_scores),
        'Joint evidence packet differs from the selected source')
    require(all(value.get('scoring_mode') == 'fresh_joint' and value.get('source') == 'fresh_distilled_0.6B'
                and math.isfinite(value['score']) and 0 < value['input_tokens'] <= budget
                for value in joint_scores), 'Invalid joint score identity or token count')
    require(record['joint_counts'] == {'reused': 0, 'fresh': len(head)},
            'Full-distilled GHRB joint scores were unexpectedly reused')
    joint = {value['file_path']: value['score'] for value in joint_scores}
    fused_head = sorted(head, key=lambda path: -(.75 * maximum[path] + .25 * joint[path] + 4 * prior[path]))
    ranking = fused_head + base_order[10:]
    require(record['orders']['C'] == ranking, 'Frozen Max/joint/prior fusion differs')
    gold = set(gold_files)
    return {'status': 'ok', 'metrics': case_metrics(ranking, gold),
            'max_metrics': case_metrics(base_order, gold), 'ranking': ranking,
            'max_ranking': base_order,
            'missing_gold': sorted(gold - set(inp['new_order']))}


def audit(run):
    load_current, rank_fixed, normalize = load_rebuild_dependencies()

    folder = Path(run).resolve()
    protocol, state = read(folder / 'protocol.json'), read(folder / 'status.json')
    require(state.get('status') == 'completed', 'HyRER GHRB run is not complete')
    mode = protocol.get('mode')
    require(mode in ('smoke', 'full'), 'Unknown HyRER GHRB run mode')
    source_rows = read(SOURCE / 'selection.json')['GHRB']
    labels_by_pos = {row['position']: row for row in source_rows}
    selected = read(folder / 'selection.json')
    expected_positions = [1, 22, 93] if mode == 'smoke' else list(range(1, 135))
    require([row['position'] for row in selected] == expected_positions,
            'HyRER selected report inventory differs from the frozen cohort')
    require(protocol['selected_reports'] == len(selected) and protocol['selection_sha256'] == json_sha(selected),
            'HyRER selection protocol differs')
    method_identity = protocol['method_identity']
    seeds = method_identity['seeds']
    require(len(seeds) == 1 and seeds[0] in SEEDS and state['seeds'] == seeds
            and {p.name for p in folder.glob('seed*') if p.is_dir()} == {f'seed{seeds[0]}'},
            'Expected exactly one matching frozen training seed')
    require(method_identity['bundle_manifest_sha256'] == sha256_file(BUNDLE / 'manifest.json'),
            'Frozen model bundle manifest changed')
    files = read(BUNDLE / 'manifest.json')['files']
    config = read(BUNDLE / 'inference.json')
    if mode == 'full':
        gate = protocol['smoke_gate']
        smoke = Path(gate['folder'])
        require(sha256_file(smoke / 'verification.json') == gate['verification_sha256']
                and gate['method_identity_sha256'] == json_sha(method_identity)
                and read(smoke / 'protocol.json')['method_identity'] == method_identity,
                'HyRER GHRB smoke gate differs from the full run')
    require(method_identity['runner_sha256'] == sha256_file(ROOT / 'scripts/experiments/run_hyrer_ghrb.py'),
            'HyRER runner implementation changed after freeze')
    require(read(SOURCE / 'analysis/verification.json')['status'] == 'passed',
            'GHRB retrieval source is no longer independently audited')
    require(method_identity['source_analysis_protocol_sha256'] ==
            sha256_file(SOURCE / 'analysis/protocol.json') and
            method_identity['source_analysis_audit_sha256'] == protocol['source_audit_sha256'] ==
            sha256_file(SOURCE / 'analysis/verification.json') and
            protocol['source_study_protocol_sha256'] == sha256_file(SOURCE / 'protocol.json'),
            'Audited GHRB source-study protocol changed')
    baseline, baseline_sha = load_current()
    source_protocol = read(SOURCE / 'protocol.json')
    require(method_identity['registered_AB_config_sha256'] == protocol['baseline_config_sha256'] == baseline_sha,
            'Registered AB baseline identity changed')
    indexes = read(folder / 'case_index.json')
    require([entry['position'] for entry in indexes] == expected_positions,
            'HyRER case index differs from frozen selection')
    require(sha256_file(folder / 'case_index.json') == read(folder / 'preparation_state.json')['case_index_sha256'],
            'HyRER case index checksum differs')

    rebuilt, cases_for_context = [], []
    source_case_hashes = {}
    for item, selected_row in zip(indexes, selected, strict=True):
        source_row = labels_by_pos[item['position']]
        require(selected_row == source_row, 'Selected GHRB report or labels differ from frozen source')
        require(all(item.get(key) == source_row[key] for key in
                    ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')),
                'GHRB case-index identity mismatch')
        src_input_path = SOURCE / 'GHRB/inputs' / f"{item['position']:04d}.json"
        src_score_path = SOURCE / 'GHRB/scores' / f"{item['position']:04d}.json"
        for path, key in ((src_input_path, 'source_input_sha256'),
                          (src_score_path, 'source_score_sha256')):
            marker = path.with_suffix('.sha256')
            require(marker.is_file() and marker.read_text().strip() == sha256_file(path),
                    'GHRB source checkpoint failed checksum validation')
            require(sha256_file(path) == item[key], 'GHRB source checkpoint differs from frozen case index')
        source_case_hashes[str(item['position'])] = {
            'input': item['source_input_sha256'], 'score': item['source_score_sha256']}
        source_input, source_score = read(src_input_path), read(src_score_path)
        expected_score_sig = legacy_fingerprint([sha256_file(src_input_path),
                            source_protocol['reranker'], source_protocol['joint_reranker']])
        require(source_score.get('input_sha256') == expected_score_sig,
                'Upstream C score differs from its input or scorer settings')
        expected_input, expected_prior = rebuild_input(source_row, source_input, baseline,
                                                       rank_fixed, normalize)
        input_path, prior_path = folder / item['input_file'], folder / item['prior_file']
        inp, prior = read(input_path), read(prior_path)
        require(inp == expected_input and prior == expected_prior,
                'Prepared HyRER model input or prior differs from independent rebuild')
        require(item['input_sha256'] == sha256_file(input_path) and
                item['prior_sha256'] == sha256_file(prior_path), 'Prepared HyRER checksum mismatch')
        require(item['input_sha256'] == json_sha(inp) and item['prior_sha256'] == json_sha(prior),
                'Prepared HyRER content digest mismatch')
        rebuilt.append((item, source_row, inp, prior))
        cases_for_context.append((item, inp))
    require(protocol['source_case_hashes'] == source_case_hashes,
            'Source checkpoint map differs from frozen protocol')
    preflight = read(folder / 'context_preflight.json')
    context_summary = audit_context(cases_for_context, preflight)
    require(preflight['runtime_context_tokens'] == CONTEXT_BUDGET and
            preflight['runtime_batch_size'] == 4 and
            preflight['full_report_and_selected_code_are_never_truncated'] is True,
            'GHRB context adaptation differs from frozen protocol')

    per_report, seed_summaries, by_project = [], {}, {}
    for seed in seeds:
        seed_folder = folder / f'seed{seed}'
        status = read(seed_folder / 'status.json')
        require(status.get('status') == 'completed' and
                status.get('completed_reports') == len(expected_positions),
                f'HyRER seed {seed} is incomplete')
        model = read(seed_folder / 'model.json')
        adapters = config['variants']['full_distilled']
        expected = {stage: files[adapters[stage + '_adapter'].format(seed=seed)
                                 + '/adapter.safetensors']['sha256'] for stage in ('max', 'joint')}
        require(model['verification']['manifest_sha256'] == method_identity['bundle_manifest_sha256']
                and model['verification']['status'] == 'passed' and model['adapter_sha256'] == expected
                and all(files[config['model_path'] + '/' + name]['sha256'] == sha
                        for name, sha in model['model_files_sha256'].items()),
                'HyRER model or seed adapter differs from the frozen bundle')
        require(model['seed'] == seed and model['variant'] == 'full_distilled' and
                model['runtime_context_tokens'] == CONTEXT_BUDGET and
                model['runtime_batch_size'] == 4, 'HyRER seed model metadata differs')
        expected_cases = {f'{position:04d}.json' for position in expected_positions}
        case_files = {path.name for path in (seed_folder / 'cases').glob('*.json')}
        require(case_files == expected_cases, f'HyRER seed {seed} prediction inventory differs')
        records = []
        for item, row, inp, prior in rebuilt:
            case_path = seed_folder / 'cases' / f"{item['position']:04d}.json"
            marker = case_path.with_suffix('.sha256')
            require(marker.is_file() and marker.read_text().strip() == sha256_file(case_path),
                    'HyRER prediction checkpoint checksum mismatch')
            prediction = read(case_path)
            require(prediction['bundle_manifest_sha256'] == method_identity['bundle_manifest_sha256'],
                    'Prediction points to another frozen bundle')
            outcome = audit_prediction(prediction, item, inp, prior, seed, model, CONTEXT_BUDGET,
                                       row['gold'])
            rec = {'position': item['position'], 'dataset_row': item['dataset_row'],
                   'repository': item['repository'], 'issue_id': item['issue_id'],
                   'status': outcome['status'], 'gold': row['gold'],
                   'missing_gold': outcome['missing_gold'],
                   'max_ranking': outcome['max_ranking'], 'ranking': outcome['ranking'],
                   'Max': outcome['max_metrics'], 'C': outcome['metrics']}
            records.append(rec)
            by_project.setdefault(item['repository'], {}).setdefault(str(seed), []).append(rec)
        seed_summaries[str(seed)] = {
            'reports': len(records), 'successful_reports': sum(row['status'] == 'ok' for row in records),
            'upstream_failed_reports': sum(row['status'] != 'ok' for row in records),
            'Max': {metric: statistics.mean(case['Max'][metric] for case in records) for metric in METRICS},
            'C': {metric: statistics.mean(case['C'][metric] for case in records) for metric in METRICS}}
        for rec in records:
            per_report.append({'seed': seed, **rec})

    metrics = {stage: seed_summaries[str(seeds[0])][stage] for stage in ('Max', 'C')}
    project_summary = {}
    for project, seed_map in sorted(by_project.items()):
        project_summary[project] = {}
        for seed, rows in seed_map.items():
            project_summary[project][seed] = {
                'reports': len(rows),
                'C': {metric: statistics.mean(item['C'][metric] for item in rows) for metric in METRICS}}
    summary = {'status': 'passed', 'mode': mode, 'reports': len(expected_positions),
               'seeds': seeds, 'seed_policy': 'One preselected training seed.',
               'denominator_policy': 'All selected reports, including upstream failures at zero.',
               'successful_reports': seed_summaries[str(seeds[0])]['successful_reports'],
               'upstream_failed_reports': seed_summaries[str(seeds[0])]['upstream_failed_reports'],
               'stage_metrics': metrics, 'per_seed': seed_summaries,
               'context_preflight': {key: value for key, value in context_summary.items()
                                     if key != 'reports'},
               'metrics': 'MAP@10, MRR@10, Top-1/5/10, Recall@10'}
    save(folder / 'summary.json', summary)
    save(folder / 'per_report.json', per_report)
    save(folder / 'per_project.json', project_summary)
    lines = [f'# GHRB · HyRER 完整蒸馏基线 · {len(selected)} 条报告', '',
             f'使用 BLRanker 0.6B 的单个训练种子 {seeds[0]}。沿用已核验的 A/B 检索分数和代码块，'
             '按当前注册配置重建候选顺序，重新运行 Max 逐块评分和 Joint 联合评分。', '',
             '为容纳完整报告和已选代码证据，两个阶段的输入上限设为 6,144 个词元，批量大小为 4。'
             '所有报告和原始标签均纳入评价，上游失败和有效排名未命中均计零。', '',
             '| 阶段 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | Recall@10 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for stage in ('Max', 'C'):
        metric = metrics[stage]
        lines.append(f"| {stage} | {metric['MAP@10']:.6f} | {metric['MRR@10']:.6f} | "
                     f"{metric['Top1']:.2%} | {metric['Top5']:.2%} | {metric['Top10']:.2%} | {metric['Recall@10']:.6f} |")
    lines += ['', f"成功执行 {summary['successful_reports']} 条，上游失败 {summary['upstream_failed_reports']} 条。"
              '逐条排名和分项目结果分别见 [per_report.json](per_report.json) 和 [per_project.json](per_project.json)。']
    (folder / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    artifacts = {path.relative_to(folder).as_posix(): sha256_file(path)
                 for path in sorted(folder.rglob('*')) if path.is_file()
                 and path.name not in ('verification.json', '.run.lock')
                 and not path.name.endswith('.tmp')}
    verification = {'status': 'passed', 'complete': len(expected_positions) == (3 if mode == 'smoke' else 134),
                    'selected_reports': len(expected_positions), 'completed_reports': len(expected_positions),
                    'successful_reports': summary['successful_reports'],
                    'upstream_failed_reports': summary['upstream_failed_reports'],
                    'seeds': seeds, 'all_predictions_audited': True,
                    'source_inputs_independently_rebuilt': True,
                    'full_report_context_preflight_independently_recomputed': True,
                    'candidate_order_and_prior_independently_rebuilt': True,
                    'chunk_scores_and_Max_aggregation_audited': True,
                    'fresh_joint_scores_and_C_fusion_audited': True,
                    'all_original_labels_in_metric_denominator': True,
                    'artifact_sha256': artifacts}
    save(folder / 'verification.json', verification)
    print(json.dumps({'status': 'passed', 'mode': mode,
                      'reports': len(expected_positions), 'summary': summary['stage_metrics']},
                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run)


if __name__ == '__main__':
    main()
