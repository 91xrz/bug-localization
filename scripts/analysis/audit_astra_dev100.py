"""Independently audit and report the completed configured-Astra100 pilot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.embeddings import digest

OUT = ROOT / 'results/astra_reranking/20261128_dev100_v1'
FIELDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')
KEYS = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
        'Top-1': 'top_1', 'Top-5': 'top_5', 'Top-10': 'top_10', 'MeanRecall@10': 'recall_at_k'}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def manual(order, gold):
    labels = set(gold)
    hits = [i for i, path in enumerate(order[:10], 1) if path in labels]
    return {'MAP@10': sum(i/r for i, r in enumerate(hits, 1))/len(labels),
            'MRR@10': 1/hits[0] if hits else 0., 'Top-1': int(1 in hits),
            'Top-5': int(any(r <= 5 for r in hits)), 'Top-10': int(bool(hits)),
            'MeanRecall@10': len(hits)/len(labels)}


def main(out):
    protocol = read(out / 'protocol.json')
    cfg = protocol['config']
    for path, expected in protocol['files_sha256'].items():
        assert sha(Path(path)) == expected, path
    selection = read(out / 'selection.json')
    source = read(ROOT / cfg['source_student'] / 'data/validation.json')
    chosen = []
    for repo, count in selection['allocation'].items():
        pool = [r for r in source if r['repository'] == repo]
        pool.sort(key=lambda r: digest([selection['seed'], *[r[k] for k in FIELDS[1:]]]))
        chosen += pool[:count]
    chosen.sort(key=lambda r: r['position'])
    assert [{k: r[k] for k in FIELDS} for r in chosen] == selection['samples']
    controls = read(out / 'controls.json')
    samples = read(out / 'samples.json')
    assert len(samples) == len(protocol['prepared']) == len(chosen) == 100
    derived = {m: [] for m in [*controls, 'Astra']}
    calls, response_ids, request_hashes = [], [], {}
    for record, item, selected in zip(samples, protocol['prepared'], selection['samples'], strict=True):
        assert all(record[k] == selected[k] for k in FIELDS)
        prepared_path = out / item['file']
        assert sha(prepared_path) == item['sha256']
        entry = read(prepared_path)
        assert sha(Path(entry['source_file'])) == entry['source_sha256']
        original = read(Path(entry['source_file']))
        assert entry['inference'] == original['inference']
        assert set(entry['ground_truth']) == set(original['ground_truth'])
        for path, checksum in original['source_sha256'].items():
            assert sha(Path(path)) == checksum
        inputs = entry['inference']
        for name, rows in controls.items():
            control = next(r for r in rows if r['position'] == record['position'])
            assert all(control[k] == selected[k] for k in FIELDS)
            value = manual(entry['control_orders'][name], entry['ground_truth'])
            if control['status'] == 'ok':
                assert all(abs(value[k]-control['metrics'][field]) < 1e-12 for k, field in KEYS.items())
            else:
                assert not entry['control_orders'][name] and not any(value.values())
            derived[name].append(value)
        folder = out / 'cases' / f"{record['position']:04d}"
        assert read(folder / 'record.json') == record
        paths = sorted(folder.glob('call_*.json'))
        assert 1 <= len(paths) <= 2
        text = '\n\n'.join('FILE '+p+'\n'+'\n\n'.join(c['text'] for c in inputs['evidence'][p]) for p in sorted(inputs['candidates']))
        user = 'BUG REPORT:\n'+inputs['query']+'\n\nCANDIDATE EVIDENCE:\n'+text
        for attempt, path in enumerate(paths):
            call = read(path)
            request = call['request']
            assert set(request) == {'model', 'instructions', 'input', 'reasoning', 'max_output_tokens', 'text', 'store', 'stream'}
            assert request['model'] == cfg['model'] and request['instructions'] == protocol['prompt']
            wanted = user
            if attempt:
                prior = read(paths[attempt-1])
                assert 'exact candidate permutation' in prior['validation_error']
                wanted += '\nPrevious output repeated or omitted a file. Return each path exactly once: '+json.dumps(sorted(inputs['candidates']))
            assert request['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': wanted}]}]
            assert request['reasoning'] == {'effort': cfg['reasoning_effort']}
            assert request['max_output_tokens'] == cfg['max_output_tokens']
            assert request['store'] is False and request['stream'] == cfg['stream']
            schema = request['text']['format']
            assert schema['type'] == 'json_schema' and schema['strict'] is True
            assert schema['schema']['properties']['ranked_files']['items']['enum'] == sorted(inputs['candidates'])
            assert digest(request) == call['request_sha256']
            assert set(call['transport']['headers']).issubset({'x-request-id', 'request-id', 'openai-processing-ms'})
            response = call['response']
            assert response['model'] == cfg['model'] or response['model'].startswith(cfg['model']+'-')
            usage = response['usage']
            assert usage['input_tokens'] >= usage.get('input_tokens_details', {}).get('cached_tokens', 0) >= 0
            assert usage['output_tokens'] >= usage.get('output_tokens_details', {}).get('reasoning_tokens', 0) >= 0
            assert usage['total_tokens'] == usage['input_tokens']+usage['output_tokens']
            calls.append(call)
            response_ids.append(response['id'])
            request_hashes[str(path.relative_to(out))] = sha(path)
        if record['status'] == 'ok':
            path = out / record['result_file']
            assert sha(path) == record['result_sha256']
            result = read(path)
            order = result['ranking']
            head = len(inputs['candidates'])
            assert len(set(order[:head])) == head and set(order[:head]) == set(inputs['candidates'])
            assert order[head:] == inputs['tail']
            response = read(paths[-1])['response']
            output = ''.join(c['text'] for message in response.get('output', []) if message.get('type') == 'message' and message.get('role') == 'assistant'
                             for c in message.get('content', []) if c.get('type') == 'output_text')
            if not output:
                output = response.get('output_text', '')
            assert json.loads(output)['ranked_files'] == order[:head]
            value = manual(order, entry['ground_truth'])
            assert all(abs(value[k]-record['metrics'][field]) < 1e-12 for k, field in KEYS.items())
            request_hashes[record['result_file']] = record['result_sha256']
        else:
            assert record['status'] == 'failed' and read(paths[-1])['status'] == 'model_failure'
            value = manual([], entry['ground_truth'])
        derived['Astra'].append(value)
    assert len(response_ids) == len(set(response_ids))
    comparison = read(out / 'comparison.json')
    for method, rows in derived.items():
        for key in KEYS:
            assert abs(statistics.fmean(r[key] for r in rows)-comparison[method]['metrics'][key]) < 1e-12
    cost = read(out / 'cost.json')
    assert cost['calls'] == len(calls)
    for key in ('input_tokens', 'output_tokens'):
        assert cost[key] == sum(c['usage'][key] for c in calls)
    stats = read(out / 'paired_statistics.json')
    for label, base in [('Astra_minus_new_ABC', 'new_ABC'), ('Astra_minus_Qwen3_8B', 'Qwen3_8B')]:
        for display, internal in KEYS.items():
            delta = statistics.fmean(a[display]-b[display] for a, b in zip(derived['Astra'], derived[base]))
            assert abs(delta-stats['contrasts'][label][internal]['delta']) < 1e-12
    diagnostics = {'failures': dict(Counter(r.get('error') for r in samples if r['status'] != 'ok'))}
    for base in ('new_ABC', 'Qwen3_8B', 'student_06B'):
        diagnostics[base] = {'top1_corrected': sum(a['Top-1'] > b['Top-1'] for a, b in zip(derived['Astra'], derived[base])),
                             'top1_broken': sum(a['Top-1'] < b['Top-1'] for a, b in zip(derived['Astra'], derived[base]))}
    save(out / 'diagnostics.json', diagnostics)
    audit = {'status': 'passed', 'reports': 100, 'actual_API_calls': len(calls), 'method_report_checks': 400,
             'protocol_sha256': sha(out / 'protocol.json'), 'samples_sha256': sha(out / 'samples.json'),
             'program_sha256': sha(Path(__file__)), 'result_sha256': request_hashes,
             'checks': ['frozen identity-hash selection and source hashes', 'exact report/code-only API payloads',
                        'no conversation state/tools/labels in requests', 'gateway-reported model identity',
                        'actual response permutations and unchanged tail', 'manual all100 metrics and paired deltas',
                        'reported token accounting; no credentials in saved request headers']}
    save(out / 'independent_audit.json', audit)
    names = {'new_ABC': '新ABC基线', 'student_06B': '0.6B蒸馏学生＋基线（开发参考）',
             'Qwen3_8B': '新ABC＋Qwen3-8B', 'Astra': '新ABC＋配置服务的GPT-6 Astra'}
    order = ['new_ABC', 'student_06B', 'Qwen3_8B', 'Astra']
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['method', 'successful', *KEYS])
        writer.writeheader()
        for method in order:
            writer.writerow({'method': method, 'successful': comparison[method]['successful_samples'], **comparison[method]['metrics']})
    lines = ['# 当前Astra接口：100条开发报告对照', '',
             '固定从上一轮167条开发数据中抽取100条：Matplotlib34、Pylint33、Sphinx33。属于历史开发/择师实验，不是盲测；学生参考已在这167条上选择过。', '',
             '| 方法 | 成功/100 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |', '|---|---:|---:|---:|---:|---:|---:|']
    for method in order:
        m = comparison[method]['metrics']
        lines.append(f'| {names[method]} | {comparison[method]["successful_samples"]} | {m["MAP@10"]:.6f} | {m["MRR@10"]:.6f} | {m["Top-1"]:.2%} | {m["Top-5"]:.2%} | {m["Top-10"]:.2%} |')
    lines.append('')
    for label, values in stats['contrasts'].items():
        for key in ('average_precision_at_k', 'top_1'):
            s = values[key]
            lo, hi = s['ci95_project_stratified_bootstrap']
            lines += [f'{label} / {key}：Δ={s["delta"]:+.6f}，项目内配对95%区间[{lo:+.6f},{hi:+.6f}]；'
                      f'四项主比较Holm p={s["p_holm_four_primary_tests"]:.6f}。', '']
    lines += [f'首位纠正/破坏：{diagnostics}。', '',
              f'Astra API调用{cost["calls"]}次，接口报告输入{cost["input_tokens"]:,}、缓存输入{cost["cached_input_tokens"]:,}、'
              f'输出{cost["output_tokens"]:,} tokens，其中报告的推理tokens为{cost["reasoning_tokens"]:,}。', '',
              f'双并发新增重排墙钟{cost["wall_seconds_this_invocation"]/60:.2f}分钟。接口未提供账单金额；'
              f'按OpenAI公开标准价计算的参考值为${cost["official_standard_price_reference_usd"]:.4f}，不代表当前转发服务实际收费。连接预检另有一次小请求，未计入100条。', '',
              '使用用户现有配置的Responses兼容转发服务，请求gpt-6-astra、high推理档位、8192输出上限、store=false，无工具或会话继承。'
              '接口返回的模型标识已核对；托管端实际权重无法独立核验。推理档位是请求与返回配置，不以模型名称或元数据替代实际能力验证。', '',
              '候选、完整原报告、代码证据、字母序展示及尾部均与8B实验一致。8B使用关闭thinking及2048输出上限，Astra使用另一推理预算，因此比较的是完整重排流程。', '',
              '采样排序键使用冻结样本完整身份字段及其校验摘要（包括正文/标签摘要），未按标签内容、召回命中或方法输赢筛选。'
              '仅3个开发项目，报告级统计不能证明广泛跨项目泛化；本轮不训练学生或据此改写默认基线。', '',
              '原始请求、响应、使用量、输入及输出哈希保存在cases/与protocol.json。独立复核见independent_audit.json。']
    (out / 'report.md').write_text('\n'.join(lines)+'\n')
    save(out / 'status.json', {'stage': 'completed', 'processed': 100, 'successful': comparison['Astra']['successful_samples'],
         'failed': comparison['Astra']['failed_samples'], 'independent_audit': 'passed'})
    print(json.dumps({'summary': {m: comparison[m]['metrics'] for m in order},
                     'diagnostics': diagnostics, 'cost': {k: cost[k] for k in ('calls', 'input_tokens', 'output_tokens', 'reasoning_tokens', 'official_standard_price_reference_usd', 'wall_seconds_this_invocation')},
                     'audit': {'status': 'passed', 'reports': 100, 'calls': len(calls)}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.wait:
        while True:
            stage = read(out / 'status.json')['stage']
            if stage in ('inference_completed_pending_audit', 'completed'):
                break
            if stage.startswith('stopped'):
                raise RuntimeError('Pilot stopped; inspect status.json')
            time.sleep(5)
    main(out)
