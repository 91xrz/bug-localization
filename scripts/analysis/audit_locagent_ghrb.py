"""Portable and source-backed verification for Java LocAgent; no model during scoring."""
from collections import Counter
import json
from pathlib import Path
import sys

import audit_locagent as audit
from verify_baseline_recovery import ROOT, read, require, reports, labels
from bug_localization.recovery.common import digest

OUT = ROOT / '.runtime/locagent-ghrb-v1'
TOOLS = {'search_code_snippets', 'get_entity_contents', 'explore_tree_structure'}
STAGES = ('original', 'recovered', 'continued', 'ranking')


def rank(samples):
    return audit.fuse_files(samples)[:10] if all(samples) else None


def usage(calls):
    return dict(calls=len(calls), **{k: sum(c[k] for c in calls)
                                    for k in ('prompt_tokens', 'completion_tokens')})


def trace(folder, row, expected, inputs_sha, targets):
    pos = row['position']
    case = folder / 'cases' / f'{pos:04d}'
    pred = read(case / 'prediction.json', expected)
    inv = read(folder / 'index/reports' / f'{pos:04d}.json', inputs_sha)
    require(pred['report'] == row == inv['report'] and pred['input_sha256'] == inputs_sha and
            pred['candidates_sha256'] == inv['candidates_sha256'], 'Mismatched Java prediction or source set')
    require(all(set(files or []) <= inv['records'].keys() for files in
                [*(pred[k] for k in STAGES), pred['observed']]), 'Off-inventory Java paths')
    samples, stats = [], dict(steps=[], repairs=[], extensions=[])
    for key, info in pred['calls'].items():
        entry = read(case / 'calls' / (key + '.json'), info['sha256'])
        response = entry['response']
        request = entry['request']
        require(entry['sha256'] == digest(response) and request['model'] == 'locagent' and
                all(info[k] == response['usage'][k] for k in ('prompt_tokens', 'completion_tokens')) and
                info['prompt_tokens'] + request['max_tokens'] <= 32768 and
                info['finish_reason'] == response['choices'][0]['finish_reason'], 'Mismatched model call')
        kind = 'extensions' if key.startswith('extend_') else 'repairs' if '_repair_' in key else 'steps'
        stats[kind].append(info)
    for sample in pred['samples']:
        i = sample['sample']
        require(set(sample['files']) <= inv['records'].keys(), 'Off-inventory Java trajectory')
        for event in sample['tools']:
            require(event['status'] in ('ok', 'error') and event['name'] in TOOLS and
                    set(event['observed']) <= inv['records'].keys(), 'Invalid Java tool event')
        samples.append(dict(index=i, first=sample['first'], files=sample['files'], steps=sample['steps'],
                            repairs=sum(key.startswith(f's{i}_repair_') for key in pred['calls']),
                            failure=sample['failure'], parse_errors=len(sample['parse_errors']),
                            tools=[{k: e[k] for k in ('step', 'name', 'status', 'observed', 'abbreviated')}
                                   for e in sample['tools']]))
    hits = {name: [i for i, p in enumerate(pred[name] or [], 1) if p in targets] for name in STAGES}
    return dict(report=row, status=pred['status'], prediction_sha256=expected, inputs_sha256=inputs_sha,
                candidates_sha256=pred['candidates_sha256'], source_files=inv['total_files'],
                graph=pred['graph'], gold_count=len(targets), eligible_gold=len(targets & inv['records'].keys()),
                hits=hits, samples=samples,
                usage={k: usage(v) for k, v in stats.items()}, **{k: pred[k] for k in STAGES})


def export(folder=OUT):
    sys.path.insert(0, str(ROOT / 'scripts/experiments'))
    import run_locagent_ghrb as runner
    runner.execute(folder, replay=True)
    receipt = read(folder / 'complete.json')
    inventory = read(folder / 'index/complete.json')
    targets = labels('ghrb')
    data = [trace(folder, r, receipt[str(r['position'])], inventory[str(r['position'])],
                  set(targets[r['position']])) for r in reports('ghrb')]
    return ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in data)


def experiment_manifest(folder):
    settings, server = read(folder / 'manifest.json'), read(folder / 'server.json')
    require(server['model_sha256'] == settings['config']['model_sha256'] and
            server['binary_sha256'] == settings['server_sha256'], 'Unexpected Java model or server')
    return dict(settings, predictions_sha256=digest(read(folder / 'complete.json')))


def check_manifest(settings, records):
    require(settings['config'] == read(ROOT / 'configs/experiments/locagent_ghrb.json') and
            settings['model_revision'] == audit.MODEL_REVISION and
            settings['config']['author_commit'] == audit.AUTHOR_COMMIT, 'Unexpected LocAgent revision')
    for key, name in [('index_sha256', 'inputs_sha256'), ('predictions_sha256', 'prediction_sha256')]:
        require(settings[key] == digest({str(n): r[name] for n, r in records.items()}),
                'Unexpected Java receipt set')


def verify_record(r):
    samples = r['samples']
    require([s['index'] for s in samples] == [0, 1] and
            all(1 <= s['steps'] <= 20 and 0 <= s['repairs'] <= 2 for s in samples),
            'Two bounded independent trajectories are required')
    observed = []
    for s in samples:
        require((bool(s['first']) and s['files'] == s['first'] and not s['failure'] and not s['repairs']) or
                (not s['first'] and s['failure'] and (not s['files'] or s['repairs'])),
                'Invalid trajectory repair')
        require(len(set(s['files'])) == len(s['files']), 'Repeated trajectory path')
        steps = [e['step'] for e in s['tools']]
        require(steps == sorted(set(steps)) and all(1 <= n <= s['steps'] for n in steps),
                'Duplicate or out of range tool step')
        for e in s['tools']:
            require(e['name'] in TOOLS and e['status'] in ('ok', 'error') and
                    (e['status'] == 'ok' or not e['observed']) and len(e['observed']) == len(set(e['observed'])),
                    'Invalid tool evidence')
            if e['status'] == 'ok':
                observed.append(e['observed'])
    head = rank([s['files'] for s in samples])
    require(r['original'] == rank([s['first'] for s in samples]) and r['recovered'] == head and
            r['status'] == ('ok' if head else 'failed'), 'Changed LocAgent MRR fusion')
    continued = r['continued']
    if head:
        require(continued is None or (len(continued) == 10 and continued[:len(head)] == head),
                'Changed LocAgent continuation prefix')
        own = list(dict.fromkeys(head + audit.fuse_files(observed) + (continued or [])))[:10]
        require(r['ranking'] == own, 'Changed Java evidence ordering')
    else:
        require(continued is None and r['ranking'] is None, 'Nonzero partial Java prediction')
    require(r['usage']['repairs']['calls'] == sum(s['repairs'] for s in samples),
            'Inconsistent recovery budget')
    steps = sum(s['steps'] for s in samples)
    require(steps - len(samples) <= r['usage']['steps']['calls'] <= steps and
            all(u['calls'] >= 0 and u['prompt_tokens'] >= 0 and u['completion_tokens'] >= 0
                for u in r['usage'].values()), 'Inconsistent trajectory budget')
    if continued:
        require((r['usage']['extensions']['calls'] > 0) == (len(head) < 10),
                'Inconsistent continuation budget')
    status = {}
    for name in STAGES:
        paths = r[name] or []
        hits = r['hits'][name]
        require(len(set(paths)) == len(paths) <= 10 and all(p.endswith('.java') and not Path(p).is_absolute()
                and '..' not in Path(p).parts for p in paths), 'Invalid Java file paths')
        require(hits == sorted(set(hits)) and all(1 <= h <= len(paths) for h in hits) and
                r['gold_count'] > 0 and len(hits) <= r['eligible_gold'] <= r['gold_count'],
                'Invalid Java hit positions')
        for rank_no, path in enumerate(paths, 1):
            require(status.setdefault(path, rank_no in hits) == (rank_no in hits),
                    'Same Java file scored inconsistently')
    require(sum(status.values()) <= r['eligible_gold'], 'Too many different Java hits')
    if head:
        for name in ('continued', 'ranking'):
            if r[name]:
                require([i for i in r['hits'][name] if i <= len(head)] == r['hits']['recovered'],
                        'Hit changes within an unchanged prefix')
    if r['original']:
        require(r['hits']['original'] == r['hits']['recovered'], 'Changed original success')
    nodes, edges = r['graph']['nodes'], r['graph']['edges']
    require(0 < nodes['file'] <= r['source_files'] and sum(nodes.values()) == edges['contains'] + 1,
            'Invalid Java graph dimensions')
    require(all(len(r[k]) == 64 for k in ('prediction_sha256', 'inputs_sha256', 'candidates_sha256')),
            'Missing Java receipts')


def checked_records(body):
    result = {}
    for line in body.splitlines():
        item = json.loads(line)
        verify_record(item)
        position = item['report']['position']
        require(position == len(result)+1, 'Duplicate or out-of-order Java report')
        result[position] = item
    require(len(result) == 134, 'Missing Java LocAgent reports')
    return result


def case_rows(records):
    result = []
    for item in records.values():
        identity = item['report']
        events = [event for s in item['samples'] for event in s['tools']]
        counts = Counter(e['name'] for e in events)
        data = {k: identity[k] for k in ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')}
        data.update(source_files=item['source_files'], eligible_files=item['graph']['nodes']['file'],
                    partial_parses=item['graph']['syntax_error_files'], graph_nodes=sum(item['graph']['nodes'].values()),
                    **{k: item['graph']['edges'].get(k, 0) for k in ('contains', 'imports', 'inherits', 'invokes')},
                    **{k: counts[k] for k in sorted(TOOLS)}, tool_errors=sum(e['status'] == 'error' for e in events),
                    abbreviated_results=sum(e['abbreviated'] for e in events),
                    parse_errors=sum(s['parse_errors'] for s in item['samples']))
        for sample in item['samples']:
            prefix = 'trajectory_' + str(sample['index']) + '_'
            data.update({prefix + 'steps': sample['steps'], prefix + 'reason': sample['failure'],
                         prefix + 'repairs': sample['repairs'], prefix + 'files': len(sample['files'])})
        for k in ('steps', 'repairs', 'extensions'):
            data[k + '_calls'] = item['usage'][k]['calls']
        for k in ('calls', 'prompt_tokens', 'completion_tokens'):
            data[k] = sum(u[k] for u in item['usage'].values())
        evidence = {p for event in events for p in event['observed']}
        added = (item['ranking'] or [])[len(item['recovered'] or []):]
        data.update(status=item['status'], gold_count=item['gold_count'], eligible_gold=item['eligible_gold'],
                    from_tools=sum(p in evidence for p in added), from_extension=sum(p not in evidence for p in added))
        for k in STAGES:
            hits = item['hits'][k]
            data[k + '_files'] = len(item[k] or [])
            data[k + '_hits'] = ' '.join(map(str, hits))
            data[k + '_AP10'] = sum(j/i for j, i in enumerate(hits, 1))/item['gold_count']
        result.append(data)
    return result


def check_case(row, proof):
    require(all(row[k] == str(proof['report'][k]) for k in ('position', 'dataset_row', 'repository', 'issue_id'))
            and int(row['gold_count']) == proof['gold_count'], 'Misaligned Java report')
    for view, key in [('original', 'original'), ('recovered', 'recovered'), ('expanded', 'recovered'),
                      ('distinct10', 'continued'), ('own10', 'ranking'), ('native10', 'ranking')]:
        size = -1 if proof[key] is None else len(proof[key])
        require(size == int(row[view+'_len']) and proof['hits'][key] == list(map(int, row[view+'_hits'].split())),
                'Java hits or depth not supported by the saved evidence')


def budget(proof, view):
    usage = proof['usage']
    stages = ['steps']
    if view != 'original':
        stages.append('repairs')
    if view == 'distinct10':
        stages.append('extensions')
    if view not in ('original', 'recovered', 'expanded', 'distinct10'):
        return {}
    result = {k: sum(usage[s][k] for s in stages) for k in ('calls', 'prompt_tokens', 'completion_tokens')}
    result['extra_calls'] = usage['extensions']['calls'] if view == 'distinct10' else 0
    return result


def compare_protocol(folder, receipts):
    """Independently compare the original text converter. No dispatch of the model's instructions."""
    import os
    from bug_localization.locagent_java_tools import UPSTREAM, java_protocol
    protocol = java_protocol(audit)
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    sys.path[:0] = [str(UPSTREAM), str(ROOT / '.runtime/locagent/deps'), str(ROOT / '.runtime/agentless-deps')]
    from util.runtime import fn_call_converter as upstream
    from util.runtime.exceptions import FunctionCallConversionError, FunctionCallValidationError
    tools = protocol['tools']
    messages = [dict(role='system', content=protocol['system']), dict(role='user', content='issue')]
    messages += [dict(role='tool', name=name, content='OBSERVATION:\nexample') for name in sorted(TOOLS)]
    reference = upstream.convert_fncall_messages_to_non_fncall_messages(
        messages, tools, add_in_context_learning_example=False)
    require(reference == audit.wire_messages(messages, protocol), 'Changed tool prompt or message structure')
    totals = Counter()
    for pos, sha in receipts.items():
        case = folder / 'cases' / f'{int(pos):04d}'
        pred = read(case / 'prediction.json', sha)
        for key, info in pred['calls'].items():
            if '_step_' not in key:
                continue
            entry = read(case / 'calls' / (key + '.json'), info['sha256'])
            require(entry['request']['messages'][0] == reference[0], 'Unexpected Java tool definitions')
            raw = entry['response']['choices'][0]['message']['content']
            if info['finish_reason'] != 'stop' or not raw or not raw.strip():
                totals['unfinished'] += 1
                continue
            try:
                kind, parsed = audit.parse_response(raw, tools)
            except (ValueError, TypeError):
                kind, parsed = 'invalid', None
            try:
                message, = upstream.convert_non_fncall_messages_to_fncall_messages(
                    [dict(role='assistant', content=raw)], tools)
            except (FunctionCallConversionError, FunctionCallValidationError, ValueError, TypeError):
                require(kind == 'invalid', 'Rejected by upstream converter only')
            else:
                if message.get('tool_calls'):
                    call, = message['tool_calls']
                    name = call['function']['name']
                    args = json.loads(call['function']['arguments'])
                    if name == 'finish':
                        combined = next(iter(args.values()), '') + '\n' + message['content']
                        require(kind == 'finish' and parsed.strip() == combined.strip(), 'Changed finish text')
                    else:
                        require(kind == 'tool' and parsed == dict(name=name, arguments=args), 'Changed tool call')
                else:
                    require(kind == 'message' or (kind == 'finish' and '<finish>' in raw),
                            'Disagreement about plain model message')
            totals[kind] += 1
    return totals


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Cross-check the original LocAgent message converter offline.')
    parser.add_argument('--output', type=Path, default=OUT)
    root = parser.parse_args().output
    receipts = read(root / 'complete.json')
    require(set(receipts) == {str(i) for i in range(1, 135)}, 'Missing Java reports')
    print(compare_protocol(root, receipts))
