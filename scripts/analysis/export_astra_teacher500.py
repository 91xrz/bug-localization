"""Audit teacher500 and export complete, explicitly masked distillation records."""
import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.embeddings import digest

OUT = ROOT / 'results/astra_reranking/20261128_teacher500_v1'
FIELDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')
KEYS = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k', 'Top-1': 'top_1',
        'Top-5': 'top_5', 'Top-10': 'top_10', 'MeanRecall@10': 'recall_at_k'}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            text = json.dumps(row, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
            handle.write(text+'\n')
    with path.open(encoding='utf-8') as handle:
        if [json.loads(line) for line in handle] != rows:
            raise ValueError('JSONL serialization differs')


def manual(order, gold):
    if not gold:
        return {k: 0. for k in KEYS}
    labels = set(gold)
    hit = [i for i, p in enumerate(order[:10], 1) if p in labels]
    return {'MAP@10': sum(i/r for i, r in enumerate(hit, 1))/len(labels),
            'MRR@10': 1/hit[0] if hit else 0., 'Top-1': int(1 in hit), 'Top-5': int(any(r <= 5 for r in hit)),
            'Top-10': int(bool(hit)), 'MeanRecall@10': len(hit)/len(labels)}


def inverse_ranks(head, order):
    if len(order) != len(head) or len(set(order)) != len(order) or set(order) != set(head):
        raise ValueError('Teacher labels require a complete head permutation')
    return [order.index(p) for p in head]


def main(out):
    protocol = read(out / 'protocol.json')
    cfg = protocol['config']
    for path, checksum in protocol['files_sha256'].items():
        assert sha(Path(path)) == checksum, path
    for path, checksum in protocol['copied_artifact_sha256'].items():
        assert sha(out / path) == checksum, path
    records = read(out / 'samples.json')
    assert len(records) == 500 and [r['position'] for r in records] == list(range(1, 501))
    old_root = ROOT / cfg['source_splits']
    old_splits = {s: read(old_root / 'data' / (s+'.json')) for s in ('train', 'validation')}
    originals = {r['position']: (s, r) for s, rows in old_splits.items() for r in rows}
    assert len(originals) == 500
    dataset = {'train': [], 'validation': []}
    teacher_rows = []
    controls = read(out / 'controls.json')
    metrics = {k: [] for k in ('new_ABC', 'Qwen3_8B', 'Astra')}
    call_hashes, response_ids = {}, []
    calls_by_origin = {'new': [], 'reused': []}
    source_checks = 0
    restored = {}
    for record, item in zip(records, protocol['prepared'], strict=True):
        path = out / item['file']
        assert sha(path) == item['sha256']
        entry = read(path)
        assert all(record[k] == entry['sample'][k] for k in FIELDS)
        assert record['prepared_sha256'] == item['sha256']
        assert sha(Path(entry['source_file'])) == entry['source_file_sha256']
        original_source = read(Path(entry['source_file']))
        for name, checksum in original_source['source_sha256'].items():
            assert sha(Path(name)) == checksum
            source_checks += 1
        split, old = originals[record['position']]
        assert all(old[k] == record[k] for k in FIELDS)
        row = {k: copy.deepcopy(v) for k, v in old.items() if not k.startswith('teacher_')}
        row.update(teacher_ok=False, teacher_ranks=None, teacher_scope='fixed_newABC_top10_only',
                   teacher_source_model=cfg['model'], teacher_generation_source=record['generation_source'])
        case = out / 'cases' / f"{record['position']:04d}"
        assert read(case / 'record.json') == record
        call_paths = sorted(case.glob('call_*.json'))
        if entry['status'] != 'ready':
            assert record['position'] == 308 and record['status'] == 'failed' and not call_paths
            # Restore the actual report/labels for traceability, never fabricate a candidate list or teacher label.
            from datasets import load_from_disk
            from bug_localization.bm25 import prepare_report
            raw = load_from_disk(str(ROOT / 'datasets/swe_bench_formatted/test'))[record['dataset_row']]
            assert hashlib.sha256(json.dumps({'body': raw['body']}, sort_keys=True).encode()).hexdigest() == record['query_sha256']
            assert hashlib.sha256(str(raw['updated_files']).encode()).hexdigest() == record['labels_sha256']
            _, gold, query = prepare_report(raw, {'repository': record['repository'], 'issue_id': record['issue_id'], 'query_fields': ['body']})
            row.update(query=query, gold=gold, teacher_error=record['error'], raw_report_restored_for_failure=True)
            inference = {'query': query, 'candidates': [], 'evidence': {}, 'tail': []}
            restored[str(record['position'])] = {'query_hash_verified': True, 'label_hash_verified': True}
            explanation, teacher_order, response_model, response_id = None, [], None, None
            for name in metrics:
                metrics[name].append(manual([], gold))
        else:
            inference = entry['inference']
            assert inference == original_source['inference']
            assert old['query'] == inference['query'] and old['head'] == inference['candidates'] and old['tail'] == inference['tail']
            gold = entry['ground_truth']
            assert set(old['gold']) == set(gold)
            assert 1 <= len(call_paths) <= 2
            content = '\n\n'.join('FILE '+p+'\n'+'\n\n'.join(c['text'] for c in inference['evidence'][p]) for p in sorted(inference['candidates']))
            for attempt, call_path in enumerate(call_paths):
                call = read(call_path)
                request = call['request']
                assert set(request) == {'model', 'instructions', 'input', 'reasoning', 'max_output_tokens', 'text', 'store', 'stream'}
                text = 'BUG REPORT:\n'+inference['query']+'\n\nCANDIDATE EVIDENCE:\n'+content
                if attempt:
                    assert 'exact candidate permutation' in read(call_paths[attempt-1])['validation_error']
                    text += '\nPrevious output repeated or omitted a file. Return each path exactly once: '+json.dumps(sorted(inference['candidates']))
                assert request['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': text}]}]
                assert request['instructions'] == protocol['prompt'] and request['model'] == cfg['model']
                assert request['reasoning'] == {'effort': cfg['reasoning_effort']}
                assert request['max_output_tokens'] == cfg['max_output_tokens'] and request['store'] is False
                assert request['text']['format']['schema']['properties']['ranked_files']['items']['enum'] == sorted(inference['candidates'])
                assert digest(request) == call['request_sha256']
                response = call['response']
                assert response['model'] == cfg['model'] or response['model'].startswith(cfg['model']+'-')
                assert response['usage']['total_tokens'] == response['usage']['input_tokens']+response['usage']['output_tokens']
                response_ids.append(response['id'])
                call_hashes[str(call_path.relative_to(out))] = sha(call_path)
                calls_by_origin['reused' if item['reused_pilot'] else 'new'].append(call)
            if item['reused_pilot']:
                assert record['generation_source'] == 'reused_pilot100'
                assert sha(Path(record['cache_origin'])) == record['cache_origin_sha256']
            else:
                assert record['generation_source'] == 'new_API'
            for name in ('new_ABC', 'Qwen3_8B'):
                value = manual(entry['control_orders'][name], gold)
                control = controls[name][record['position']-1]
                if control['status'] == 'ok':
                    assert all(abs(value[k]-control['metrics'][v]) < 1e-12 for k, v in KEYS.items())
                else:
                    assert not any(value.values())
                metrics[name].append(value)
            if record['status'] == 'ok':
                result_path = out / record['result_file']
                assert sha(result_path) == record['result_sha256']
                result = read(result_path)
                last = read(call_paths[-1])['response']
                output = ''.join(c['text'] for message in last.get('output', []) if message.get('type') == 'message' and message.get('role') == 'assistant'
                                 for c in message.get('content', []) if c.get('type') == 'output_text') or last.get('output_text', '')
                returned = json.loads(output)
                teacher_order = returned['ranked_files']
                ranks = inverse_ranks(inference['candidates'], teacher_order)
                assert result['ranking'] == teacher_order+inference['tail']
                value = manual(result['ranking'], gold)
                assert all(abs(value[k]-record['metrics'][v]) < 1e-12 for k, v in KEYS.items())
                explanation, response_model, response_id = returned['reasoning'], last['model'], last['id']
                row.update(teacher_ok=True, teacher_ranks=ranks, teacher_ranked_head=teacher_order,
                           teacher_order=result['ranking'], teacher_metrics=result['metrics'], teacher_reasoning=explanation,
                           teacher_response_id=response_id, teacher_returned_model=response_model)
            else:
                assert read(call_paths[-1])['status'] == 'model_failure'
                value = manual([], gold)
                row['teacher_error'] = record['error']
                explanation, teacher_order, response_model, response_id = None, [], None, None
            metrics['Astra'].append(value)
        eligible = row['upstream_ok'] and 0 < sum(p in set(row['gold']) for p in row['head']) < len(row['head'])
        row['eligible_for_gold_ranking_loss'] = eligible
        row['eligible_for_teacher_loss'] = eligible and row['teacher_ok']
        row['teacher_provenance'] = {'prepared_sha256': item['sha256'], 'record_sha256': sha(case / 'record.json'),
                                     'generation_source': record['generation_source']}
        dataset[split].append(row)
        teacher_rows.append({'identity': {k: record[k] for k in FIELDS}, 'id': row['id'], 'split': split,
            'input': {'report': inference['query'], 'candidate_files': inference['candidates'], 'evidence': inference['evidence']},
            'baseline': {'head': row['head'], 'scores': row['baseline_scores'], 'tail': row['tail']},
            'teacher': {'valid': row['teacher_ok'], 'model_requested': cfg['model'], 'model_returned': response_model,
                        'ranked_head': teacher_order, 'ranks_aligned_to_baseline_head': row['teacher_ranks'],
                        'brief_explanation': explanation, 'explanation_factuality_verified': False,
                        'response_id': response_id, 'scope': 'Top10 only; inherited tail is not teacher supervision',
                        'error': row.get('teacher_error')},
            'supervision': {'gold_files': row['gold'], 'eligible_for_gold_ranking_loss': eligible,
                            'eligible_for_teacher_loss': row['eligible_for_teacher_loss'],
                            'teacher_top1_matches_gold': (teacher_order[0] in set(row['gold'])) if teacher_order else None},
            'provenance': row['teacher_provenance']})
    assert len(set(response_ids)) == len(response_ids)
    assert len(teacher_rows) == 500 and len(dataset['train']) == 333 and len(dataset['validation']) == 167
    projects = [{r['repository'] for r in dataset[s]} for s in ('train', 'validation')]
    assert not projects[0] & projects[1]
    norm = lambda q: hashlib.sha256(' '.join(q.casefold().split()).encode()).hexdigest()
    bodies = [{norm(r['query']) for r in dataset[s] if r['query']} for s in ('train', 'validation')]
    assert not bodies[0] & bodies[1]
    comparisons = read(out / 'comparison.json')
    reused = set(protocol['reused_positions'])
    groups = {'all500': set(range(1, 501)), 'reused100': reused, 'additional400': set(range(1, 501))-reused}
    for group, positions in groups.items():
        for name, rows in metrics.items():
            for key in KEYS:
                mean = statistics.fmean(rows[p-1][key] for p in sorted(positions))
                assert abs(mean-comparisons[group][name]['metrics'][key]) < 1e-12
    cost = read(out / 'cost.json')
    for origin, calls in calls_by_origin.items():
        assert len(calls) == cost[origin]['calls']
        for key in ('input_tokens', 'output_tokens'):
            assert sum(c['usage'][key] for c in calls) == cost[origin][key]
    data_root = out / 'distillation_dataset'
    jsonl(data_root / 'teacher_records500.jsonl', teacher_rows)
    jsonl(data_root / 'failed_records.jsonl', [r for r in teacher_rows if not r['teacher']['valid']])
    data_files = []
    for split, rows in dataset.items():
        for suffix in ('json', 'jsonl'):
            path = data_root / 'data' / (split+'.'+suffix)
            (save if suffix == 'json' else jsonl)(path, rows)
            data_files.append(path)
    source_cfg = copy.deepcopy(read(old_root / 'protocol.json')['config'])
    source_cfg.update(output=str(data_root.resolve()), teacher=str(out.resolve()), source_teacher_model=cfg['model'])
    dependencies = [out / 'protocol.json', out / 'samples.json', Path(__file__), *data_files,
                    ROOT / 'scripts/experiments/run_head_distillation.py', ROOT / 'scripts/experiments/train_c_lora.py',
                    ROOT / 'src/bug_localization/head_distillation.py', ROOT / 'src/bug_localization/reranking.py']
    save(data_root / 'protocol.json', {'config': source_cfg,
         'training_projects': sorted(projects[0]), 'validation_projects': sorted(projects[1]),
         'counts': {'train': 333, 'validation': 167}, 'source_teacher_protocol_sha256': sha(out / 'protocol.json'),
         'files_sha256': {str(p.resolve()): sha(p) for p in dependencies}, 'source_hashes': {},
         'scope': 'Data ready for the existing trainer; no training executed. Validation is development, not a new blind test.',
         'independent_sampling_unit': 'report; derived file pairs are correlated'})
    manifest = {'total_records': 500, 'valid_teacher_records': sum(r['teacher']['valid'] for r in teacher_rows),
        'invalid_teacher_records': sum(not r['teacher']['valid'] for r in teacher_rows),
        'reused_teacher_records': 100, 'new_teacher_reports_attempted': sum(r['generation_source']=='new_API' for r in records),
        'source_failure_positions': protocol['source_failure_positions'], 'restored_failed_report_metadata': restored,
        'splits': {s: {'reports': len(rows), 'valid_teacher': sum(r['teacher_ok'] for r in rows),
                      'eligible_for_gold_loss': sum(r['eligible_for_gold_ranking_loss'] for r in rows),
                      'eligible_for_teacher_loss': sum(r['eligible_for_teacher_loss'] for r in rows),
                      'projects': dict(Counter(r['repository'] for r in rows))} for s, rows in dataset.items()},
        'fields_note': 'teacher.valid means a complete, provenance-verified output, not guaranteed semantic correctness. Labels/quality fields are not model inputs. Teacher judges only the head.',
        'training_started': False,
        'files_sha256': {str(p.relative_to(data_root)): sha(p) for p in [data_root/'teacher_records500.jsonl', data_root/'failed_records.jsonl', data_root/'protocol.json', *data_files]}}
    save(data_root / 'manifest.json', manifest)
    audit = {'status': 'passed', 'reports': 500, 'method_report_checks': 1500, 'source_hash_checks': source_checks,
         'cached_artifacts_verified': len(protocol['copied_artifact_sha256']),
         'API_calls_with_responses': len(response_ids), 'new_API_calls_with_responses': len(calls_by_origin['new']),
         'protocol_sha256': sha(out / 'protocol.json'), 'samples_sha256': sha(out / 'samples.json'),
         'dataset_manifest_sha256': sha(data_root / 'manifest.json'), 'program_sha256': sha(Path(__file__)),
         'call_sha256': call_hashes, 'checks': ['all500 identities', 'exact100-cache reuse', 'source and raw request hashes',
              'report/code-only prompts and model identity', 'actual output permutation and preserved tail',
              'manual all500/pilot100/additional400 metrics', 'validity masks and no stale Qwen teacher labels',
              '333/167 project and text separation', 'JSON and JSONL roundtrip']}
    save(out / 'independent_audit.json', audit)
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['cohort', 'method', 'successful', *KEYS])
        writer.writeheader()
        for group, methods in comparisons.items():
            for method, summary in methods.items():
                writer.writerow({'cohort': group, 'method': method, 'successful': summary['successful_samples'], **summary['metrics']})
    names = {'new_ABC': '新ABC基线', 'Qwen3_8B': '新ABC＋Qwen3-8B', 'Astra': '新ABC＋当前Astra服务'}
    lines = ['# Astra教师500条：数据完成报告', '',
             f'共500条记录，{manifest["valid_teacher_records"]}条有效教师排序、{manifest["invalid_teacher_records"]}条无效记录。复用已核验100条，补充剩余报告；没有启动学生训练。', '',
             '| 范围 | 方法 | MAP@10 | Top1 | Top10 |', '|---|---|---:|---:|---:|']
    for group, methods in comparisons.items():
        for method, summary in methods.items():
            m = summary['metrics']
            lines.append(f'| {group} | {names[method]} | {m["MAP@10"]:.6f} | {m["Top-1"]:.2%} | {m["Top-10"]:.2%} |')
    lines += ['', '## 蒸馏数据', '',
              '`distillation_dataset/teacher_records500.jsonl`为完整500条；`data/train.json`和`data/validation.json`保留原333/167项目划分，另提供JSONL版本。', '',
              f'训练部分有{manifest["splits"]["train"]["eligible_for_teacher_loss"]}条同时具备有效教师排序和头部正负候选。派生排序对不视为独立报告。', '',
              '失败记录有明确的teacher.valid=false/teacher_ok=false，教师次序为空；历史上游失败308保留真实原报告与修复标签以便追溯，但没有捏造候选或教师输出。', '',
              'teacher_ranks是对baseline head的零基位置映射。teacher_order为兼容历史训练器的完整顺序，只有前十来自教师，尾部不能作为Astra判断。真实标签与质量字段仅供训练损失/评价，不进入模型输入。', '',
              '已有100条来自开发集且已用于择师，全部500也有历史观察；本轮是数据生成与描述性对照，不能声称独立盲测。', '',
              '## 用量', '',
              f'新请求获得{cost["new"]["calls"]}个API响应，输入{cost["new"]["input_tokens"]:,}、输出{cost["new"]["output_tokens"]:,} tokens；'
              f'新增阶段墙钟{cost["incremental_wall_seconds"]/60:.2f}分钟。缓存100条没有再次请求。', '',
              f'按官方价的新增参考金额${cost["new"]["official_price_reference_usd"]:.4f}，累计参考${cost["all"]["official_price_reference_usd"]:.4f}；'
              '当前服务商实际账单未知，参考值不能当作实际收费。传输失败若发生，可能存在无法计量的用量，见cost.json。', '',
              '请求gpt-6-astra/high/8192，沿用同一转发路由。只改变新请求调度并发，发生429时降到2。返回模型标识已核对，实际托管权重不可独立核验。', '',
              '独立复核见independent_audit.json，数据清单与校验和见distillation_dataset/manifest.json。']
    (out / 'report.md').write_text('\n'.join(lines)+'\n')
    (data_root / 'README.md').write_text('教师数据已准备完成；未启动训练。\n\n'
        'teacher_records500.jsonl：500条完整记录；teacher.valid为格式和来源有效性，不代表教师一定正确。\n'
        'data/train.json(.jsonl)：333条训练报告；data/validation.json(.jsonl)：167条开发报告。\n'
        'failed_records.jsonl：不能作为教师目标的记录。\n'
        '现有run_head_distillation.py的train入口可通过--output指向本目录读取这些数据，无需再次prepare。\n'
        '仅query/documents属于学生文本输入；gold与teacher_*用于损失，质量标记不能作为推理特征。'
        '前十之外的顺序是继承的基线尾部。发布或正式结论仍需另留独立评价数据。\n')
    save(out / 'status.json', {'stage': 'completed', 'records': 500, 'valid_teacher_records': manifest['valid_teacher_records'],
         'invalid_teacher_records': manifest['invalid_teacher_records'], 'reused': 100,
         'new_reports_attempted': manifest['new_teacher_reports_attempted'], 'student_training_started': False,
         'independent_audit': 'passed', 'updated_at': datetime.now(timezone(timedelta(hours=8))).isoformat()})
    print(json.dumps({'manifest': {k: v for k, v in manifest.items() if k != 'files_sha256'},
                      'all500': {m: r['metrics'] for m, r in comparisons['all500'].items()},
                      'cost': cost, 'audit': 'passed'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.wait:
        while True:
            stage = read(out / 'status.json')['stage']
            if stage in ('inference_completed_pending_export_audit', 'completed'):
                break
            if stage.startswith('stopped'):
                raise RuntimeError('Teacher generation stopped; inspect status.json')
            time.sleep(5)
    main(out)
