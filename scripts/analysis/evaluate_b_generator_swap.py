"""Import audited Qwen B/AB/Max/raw references and evaluate generator swaps.

All historical runs are read-only. Primary denominators contain successful
executions; paired comparisons additionally require identical successful rows.
"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis'), str(ROOT / 'scripts/experiments')]
from bug_localization.batch import write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file
from audit_bounded_c import metrics
from evaluate_bounded_c_full_swe import verify_scored_inputs
from run_direct_hypothesis import PROMPT_DIRECT
from bug_localization.report_hypothesis import parse_hypothesis
from bug_localization.b_generator_swap import validate_record as validate_generation_record, SETTINGS

STAGES = ('B', 'AB', 'Max', 'ABC')
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')
METRICS = ('MAP@5', 'MRR@5', 'MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@5', 'Recall@10', 'Top50', 'Recall@50')


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)
    sidecar = path.with_suffix('.sha256')
    temp = sidecar.with_suffix('.sha256.tmp')
    temp.write_text(sha256_file(path) + '\n')
    temp.replace(sidecar)


def checked(path, expected=None):
    path = Path(path)
    checksum = sha256_file(path)
    if expected is None:
        expected = path.with_suffix('.sha256').read_text().strip()
    require(checksum == expected, 'Artifact checksum changed: ' + str(path))
    return read(path)


def assert_identity(record, sample):
    require(all(record.get(key) == sample[key] for key in IDENTITY), 'Report identity mismatch')


def independent_metrics(ranking, gold):
    require(isinstance(ranking, list) and all(isinstance(path, str) for path in ranking), 'Ranking must contain paths')
    require(len(ranking) == len(set(ranking)), 'Duplicate ranked files')
    result = metrics(ranking, gold)
    at5 = ranking_metrics(ranking, gold, 5)
    result.update({'MAP@5': at5['average_precision_at_k'], 'MRR@5': at5['reciprocal_rank_at_k'],
                   'Recall@5': at5['recall_at_k']})
    return result


def raw_ranking(row):
    if row['status'] != 'ok':
        return []
    base = row['base']
    size = min(10, len(base))
    require(all(len(row[key]) == size for key in ('z', 'u', 'p')), 'Raw signal dimensions differ from Max head')
    require(all(math.isfinite(value) for key in ('z', 'u', 'p') for value in row[key]), 'Nonfinite raw signal')
    scores = [.75 * z + .25 * u + 4 * p for z, u, p in zip(row['z'], row['u'], row['p'])]
    return [base[index] for index in sorted(range(size), key=lambda index: -scores[index])] + base[size:]


def load_context(config_path):
    from datasets import load_from_disk
    config = read(config_path)
    require((config['alpha'], config['anchor_weight'], config['packet_weight'], config['prior_weight'], config['head']) ==
            (.5, .5, .25, 4, 10), 'Frozen coefficients changed')
    require(set(config['arms']) == {'mistral7b', 'qwen25coder7b'}, 'Unexpected generator arms')
    require((config['dataset'], config['split'], config['expected_samples']) == ('swe_bench_formatted', 'test', 2294),
            'Expected full SWE2294')
    selection = read(ROOT / config['selection'])
    original = read(ROOT / config['reference_recall'] / 'selection.json')
    require(selection == original and len(selection['samples']) == 2294, 'Frozen selection changed')
    require(digest(selection['samples']) == selection['selection_sha256'], 'Selection checksum mismatch')
    require([row['dataset_row'] for row in selection['samples']] == list(range(2294)), 'Full original row order required')
    require(len(selection['development_rows']) == len(set(selection['development_rows'])) == 500 and
            set(selection['development_rows']) <= set(range(2294)), 'Invalid development500 partition')
    data = load_from_disk(str(ROOT / 'datasets' / config['dataset']))[config['split']]
    require(len(data) == 2294, 'Dataset row count changed')
    metadata = ROOT / 'datasets' / config['dataset'] / config['split'] / 'dataset_info.json'
    require(sha256_file(metadata) == selection['dataset_metadata_sha256'], 'Dataset metadata changed')
    for entry in selection['samples']:
        row = data[entry['dataset_row']]
        assert_identity({'position': entry['position'], 'dataset_row': entry['dataset_row'],
            'repository': row['repo_name'], 'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha']}, entry)
        import hashlib
        require(entry['query_sha256'] == hashlib.sha256(json.dumps({'body': row.get('body')}, sort_keys=True).encode()).hexdigest()
                and entry['labels_sha256'] == hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest(),
                'Original body or labels changed')
    return config, selection, data


def requested_samples(selection, positions):
    if positions is None:
        return selection['samples']
    require(positions and len(positions) == len(set(positions)) and all(1 <= p <= len(selection['samples']) for p in positions),
            'Invalid selected positions')
    return [selection['samples'][p - 1] for p in sorted(positions)]


def verify_model(config, output):
    """Hash weights once; later imports reuse that proof only with identical file stats."""
    recall = ROOT / config['reference_recall']
    identity = read(recall / 'generation_identity/0.json')
    require(identity == read(recall / 'generation_identity/1.json'), 'Reference generation workers differ')
    required = {'model': config['reference_model'], 'prompt': PROMPT_DIRECT, 'dtype': 'bfloat16',
                'do_sample': False, 'thinking': False, 'max_input_tokens': 16384, 'max_new_tokens': 1024}
    require(all(identity.get(key) == value for key, value in required.items()), 'Original Qwen generator protocol changed')
    require(config['max_input_tokens'] == 16384 and config['max_new_tokens'] == 1024 and config['do_sample'] is False,
            'New generator budgets are not paired with Qwen')
    require(identity['transformers'] == version('transformers') and identity['torch'] == version('torch'),
            'Reference generator runtime versions differ')
    model = ROOT / config['reference_model']
    stats = {name: {'size': (model / name).stat().st_size, 'mtime_ns': (model / name).stat().st_mtime_ns,
                    'ctime_ns': (model / name).stat().st_ctime_ns, 'inode': (model / name).stat().st_ino}
             for name in identity['files']}
    proof_path = output / 'reference/model_verification.json'
    if proof_path.exists():
        proof = checked(proof_path)
        require(proof['identity'] == identity and proof['file_stats'] == stats, 'Verified Qwen assets changed; do not mix references')
    else:
        for name, expected in identity['files'].items():
            require(sha256_file(model / name) == expected, 'Reference Qwen model/tokenizer checksum mismatch: ' + name)
        save(proof_path, {'identity': identity, 'file_stats': stats, 'model_path': str(model.resolve()),
                         'verified_at': datetime.now(timezone.utc).isoformat(),
                         'verification': 'Every frozen model/tokenizer file SHA256 verified; reuse requires unchanged inode/size/mtime/ctime'})
    from transformers import AutoTokenizer
    return identity, AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)


def verify_generation(saved, sample, report, identity, tokenizer):
    require(saved['sample'] == sample and saved['identity'] == identity, 'Qwen cache sample/model identity changed')
    payload = {'original_report': report}
    require(saved['payload'] == payload and saved['key'] == digest({'identity': identity, 'payload': payload}),
            'Qwen cache payload/key changed')
    messages = [{'role': 'system', 'content': PROMPT_DIRECT},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    old_ids = tokenizer(rendered)['input_ids']
    new_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                           add_generation_prompt=True, enable_thinking=False)
    require(old_ids == new_ids == tokenizer(rendered, add_special_tokens=False)['input_ids'],
            'Native Qwen template changed the historical input token IDs')
    require(saved['input_tokens'] == len(old_ids), 'Stored Qwen input token count differs from actual prompt')
    failure = saved.get('generation_error')
    if failure == 'Input exceeds limit':
        require(len(old_ids) > identity['max_input_tokens'] and not saved['query'], 'Invalid original overlength failure')
    else:
        require(len(old_ids) <= identity['max_input_tokens'] and 0 < saved['output_tokens'] <= identity['max_new_tokens'],
                'Stored Qwen token budget changed')
        error = None
        try:
            hypothesis = parse_hypothesis(saved['raw'], saved['finished'])
        except ValueError as exc:
            error = str(exc)
            hypothesis = {key: '' for key in ('conflict', 'context', 'functionality', 'logic')}
        query = '\n'.join(hypothesis[key] for key in ('context', 'functionality', 'logic') if hypothesis[key])
        require(failure == error and saved['hypothesis'] == hypothesis and saved['query'] == query,
                'Original Qwen response parse or failure was changed')
    return {'input_ids_sha256': digest(old_ids), 'input_tokens': len(old_ids), 'native_equals_historical': True,
            'output_token_count': saved.get('output_tokens'), 'original_finished': saved.get('finished'),
            'output_token_ids_available': False, 'original_failure': failure}


def prepare_reference(config, selection, data, positions=None):
    output = ROOT / config['output']
    reference = output / 'reference'
    samples = requested_samples(selection, positions)
    identity, tokenizer = verify_model(config, output)
    recall, raw = ROOT / config['reference_recall'], ROOT / config['reference_raw']
    require(read(recall / 'verification.json')['status'] == read(raw / 'verification.json')['status'] == 'passed',
            'Reference evaluations did not pass their independent audits')
    require(read(raw / 'selection.json') == selection, 'Raw reference selection differs')
    protocol = read(raw / 'protocol.json')
    protocol_hash = sha256_file(raw / 'protocol.json')
    ledger = read(raw / 'evaluation_sources_sha256.json')
    require(ledger[str((raw / 'protocol.json').resolve())] == protocol_hash, 'Audited raw protocol changed')
    prepared_index = checked(raw / 'prepared_index.json', protocol['prepared_index_sha256'])
    indexes = {entry['position']: entry for entry in prepared_index}
    published = {entry['position']: entry for entry in read(raw / 'per_report.json')}
    h0 = {entry['position']: entry for entry in read(recall / 'H0/samples.json')}
    source_headers = {str(path.resolve()): sha256_file(path) for path in (
        recall / 'verification.json', recall / 'H0/samples.json', raw / 'verification.json', raw / 'protocol.json',
        raw / 'per_report.json', raw / 'evaluation_sources_sha256.json', raw / 'prepared_index.json')}
    import_protocol = {'selection_sha256': selection['selection_sha256'], 'config': config,
        'qwen_identity_sha256': digest(identity), 'reference_sources': source_headers,
        'method': 'Qwen3 B from full H0; AB/Max/raw ABC from independently audited full raw scores',
        'coefficients': {'alpha': .5, 'anchor_weight': .5, 'packet_weight': .25, 'prior_weight': 4},
        'failure_policy': 'Original failures preserved and excluded from primary denominators; no repair or A fallback'}
    if (reference / 'protocol.json').exists():
        require(checked(reference / 'protocol.json') == import_protocol, 'Reference import protocol changed')
    else:
        save(reference / 'protocol.json', import_protocol)
    for sample in samples:
        pos = sample['position']
        target = reference / 'cases' / f'{pos:04d}.json'
        if target.exists():
            current = checked(target)
            assert_identity(current, sample)
            for path, checksum in current['source_files_sha256'].items():
                require(sha256_file(Path(path)) == checksum, 'Imported original reference source changed')
            continue
        row = data[sample['dataset_row']]
        gold = ast.literal_eval(row['updated_files'])
        generation_path = recall / 'generation' / f'{pos:04d}.json'
        generation = read(generation_path)
        token_audit = verify_generation(generation, sample, row['body'], identity, tokenizer)
        original = h0[pos]
        assert_identity(original, sample)
        entry = indexes[pos]
        prepared_path = raw / entry['path']
        prepared = checked(prepared_path, entry['sha256'])
        scored_path = raw / 'scored' / f'{pos:04d}.json'
        scored = checked(scored_path)
        for path in (prepared_path, scored_path):
            require(sha256_file(path) == ledger[str(path.resolve())], 'Raw reference changed after independent audit')
        require(scored['prepared_sha256'] == entry['sha256'] and scored['protocol_sha256'] == protocol_hash,
                'Raw scores are not bound to original preparation')
        for value in (prepared, scored, published[pos]):
            assert_identity(value, sample)
            require(value['gold'] == gold, 'Original labels differ from raw reference')
        verify_scored_inputs(prepared, scored)
        require(scored['status'] == original['status'], 'Original B and raw statuses differ')
        rankings = {name: [] for name in STAGES}
        paths = [generation_path, prepared_path, scored_path]
        if scored['status'] == 'ok':
            require(not generation.get('generation_error'), 'Successful original B has a failed generation')
            b_path = recall / original['result_file']
            b = checked(b_path, original['result_sha256'])
            assert_identity(b, sample)
            require(b['ground_truth'] == gold and b['query'] == generation['query'], 'Original B query/gold changed')
            rankings = {'B': [item['file_path'] for item in b['ranking'][:50]], 'AB': scored['ab_order'],
                        'Max': scored['base'], 'ABC': raw_ranking(scored)}
            require(ranking_metrics(rankings['B'], gold, 10) == original['metrics'], 'Original B metrics changed')
            for stage, source in (('AB', 'AB'), ('Max', 'Max'), ('ABC', 'raw')):
                require(rankings[stage] == published[pos]['methods'][source]['ranking'], 'Reconstructed original ranking differs')
                require(metrics(rankings[stage], gold) == published[pos]['methods'][source]['metrics'], 'Original raw metrics mismatch')
            paths.append(b_path)
        else:
            require(bool(generation.get('generation_error')), 'Original failed reference lacks generation diagnostic')
        record = {**sample, 'status': scored['status'], 'gold': gold, 'rankings': rankings,
            'metrics_by_method': {stage: independent_metrics(ranking, gold) for stage, ranking in rankings.items()},
            'error_type': original.get('error_type'), 'error': original.get('error'), 'generation_audit': token_audit,
            'source_files_sha256': {str(path.resolve()): sha256_file(path) for path in paths},
            'reference_protocol_sha256': sha256_file(reference / 'protocol.json')}
        save(target, record)
        print(f'Reference {pos}/2294: {record["status"]}', flush=True)
    records = [checked(reference / 'cases' / f"{sample['position']:04d}.json") for sample in selection['samples']
               if (reference / 'cases' / f"{sample['position']:04d}.json").exists()]
    report = model_summary(records, selection['samples'])
    report.update(model='qwen3_reference', selected_scope='smoke' if positions else 'full',
                  reference_protocol_sha256=sha256_file(reference / 'protocol.json'))
    save(reference / 'summary.json', report)
    save(output / 'baseline_summary.json', report)
    return report


def arm_context(folder, config, selection):
    """Verify frozen scientific identities once, without loading model weights."""
    protocol_path = folder / 'downstream_protocol.json'
    if not protocol_path.exists():
        return None
    protocol = read(protocol_path)
    identity = read(folder / 'generation_identity.json')
    require(protocol['config'] == config and protocol['selection_sha256'] == selection['selection_sha256'],
            'Downstream scientific configuration changed')
    require(protocol['generation_identity_sha256'] == digest(identity), 'Downstream generator identity changed')
    require(identity['arm'] == folder.name and identity['model_path'] == config['arms'][folder.name]['model_path']
            and identity['generation_settings'] == SETTINGS and identity['prompt'] == PROMPT_DIRECT
            and identity['selection_sha256'] == selection['selection_sha256'], 'Generator scientific protocol changed')
    for inventory in ('code_sha256', 'source_sha256'):
        for name, checksum in protocol[inventory].items():
            require(sha256_file(ROOT / name) == checksum, 'Downstream frozen source changed: ' + name)
    raw = read(ROOT / config['reference_raw'] / 'protocol.json')
    require(all(protocol[name] == raw[name] for name in ('max_config', 'joint_config', 'model_identity')),
            'Replacement scorer differs from original Qwen reference')
    from transformers import AutoTokenizer
    model = ROOT / identity['model_path']
    for name, checksum in identity['model_files_sha256'].items():
        if not name.endswith(('.safetensors', '.bin')):
            require(sha256_file(model / name) == checksum, 'New model configuration/tokenizer changed')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    require(tokenizer.chat_template == identity['chat_template'], 'Native chat template changed')
    return {'protocol': protocol, 'protocol_sha256': sha256_file(protocol_path), 'identity': identity,
            'tokenizer': tokenizer, 'source_hashes': {}}


def audit_new_generation(path, sample, report, context):
    identity, tokenizer = context['identity'], context['tokenizer']
    value = validate_generation_record(path, sample, report, identity)
    ids = tokenizer.apply_chat_template([{'role': 'system', 'content': PROMPT_DIRECT},
        {'role': 'user', 'content': json.dumps({'original_report': report}, ensure_ascii=False)}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
    require(value['input_tokens'] == len(ids) and value['input_token_ids_sha256'] == digest(ids),
            'New B native input token IDs changed')
    output_ids = value['output_token_ids']
    require(value['output_tokens'] == len(output_ids) and len(output_ids) <= 1024, 'New B output token budget changed')
    if value.get('error_type') == 'InputTooLong':
        require(not output_ids and len(ids) > 16384, 'Invalid overlength generation failure')
    else:
        require(len(ids) <= 16384 and len(output_ids) > 0, 'Generation used invalid input/output budget')
        require(value['finished'] == (output_ids[-1] in identity['eos_token_ids']), 'Generation EOS status changed')
        require(value['finished'] or len(output_ids) == 1024, 'Early non-EOS stop is infrastructure pending')
        require(tokenizer.decode(output_ids, skip_special_tokens=True).strip() == value['raw'], 'Generated response differs from token IDs')
    return value


def verify_new_preparation(folder, prepared, generation, sample, gold, context):
    """Reconstruct the replacement-specific pool/prior/evidence from full A/B."""
    protocol = context['protocol']
    require(prepared['protocol_sha256'] == context['protocol_sha256']
            and prepared['generation_sha256'] == sha256_file(folder / 'generation' / f"{sample['position']:04d}.json")
            and prepared['gold'] == gold, 'Prepared input binding changed')
    if prepared['status'] != 'ok':
        return
    b_path = folder / prepared['b_result_file']
    b = checked(b_path, prepared['b_result_sha256'])
    assert_identity(b, sample)
    require(b['ranking'] == prepared['b_ranking'] and b['query'] == generation['query']
            and b['ground_truth'] == gold and b['protocol_sha256'] == context['protocol_sha256'], 'Replacement B retrieval changed')
    query = checked(folder / 'query_vectors' / f"{sample['position']:04d}.json", b['query_vector_sha256'])
    require(query['query'] == generation['query'] and query['embedding_identity'] == protocol['query_embedding_identity']
            and query['generation_sha256'] == prepared['generation_sha256']
            and query['protocol_sha256'] == context['protocol_sha256'], 'Replacement B vector query/model binding changed')
    import numpy as np
    vector = np.asarray(query['vector'], dtype='<f4')
    require(vector.shape == (1024,) and np.isfinite(vector).all()
            and hashlib.sha256(vector.tobytes()).hexdigest() == query['vector_sha256'], 'Replacement B query vector changed')
    for name, checksum in prepared['source_hashes'].items():
        if name not in context['source_hashes']:
            context['source_hashes'][name] = sha256_file(ROOT / name)
        require(context['source_hashes'][name] == checksum, 'Prepared source candidate/chunk inventory changed')
    a, b = prepared['a_ranking'], prepared['b_ranking']
    require({r['file_path'] for r in a} == {r['file_path'] for r in b}, 'Replacement B changed full candidates')
    def normalized(rows):
        high, low = rows[0]['score'], rows[min(49, len(rows) - 1)]['score']
        return {r['file_path']: max(0., min(1., (r['score'] - low) / (high - low))) if high > low else 0. for r in rows}
    an, bn = normalized(a), normalized(b)
    union = {r['file_path'] for rows in (a[:50], b[:50]) for r in rows}
    require(set(prepared['anchor']) == union, 'Anchor normalization inventory differs from replacement A/B union')
    prior = {p: .5 * an[p] + .5 * bn[p] + .5 * prepared['anchor'][p] for p in union}
    ar, br = ({r['file_path']: r for r in rows} for rows in (a, b))
    expected = sorted(union, key=lambda p: (-prior[p], br[p]['rank'], ar[p]['rank'], p))[:50]
    require(prepared['ab_order'] == expected and prepared['prior'] == {p: prior[p] for p in expected}, 'AB pool/prior changed')
    chosen = {}
    for p in expected:
        chosen[p] = [ar[p]['top_chunk_ids'][0]]
        for cid in br[p]['top_chunk_ids']:
            if len(chosen[p]) == 3:
                break
            if cid not in chosen[p]:
                chosen[p].append(cid)
    require(prepared['chunk_ids'] == chosen, 'Replacement A-best/B-fill evidence selection changed')
    require({d['chunk_id']: d['file_path'] for d in prepared['documents']} ==
            {cid: p for p, ids in chosen.items() for cid in ids}, 'Selected evidence text inventory changed')


def validate_arm_record(folder, sample, gold, report, context):
    pos = sample['position']
    path = folder / 'scored' / f'{pos:04d}.json'
    if not path.exists():
        return None
    row = checked(path)
    require(context is not None and row['protocol_sha256'] == context['protocol_sha256'], 'Scored protocol changed')
    assert_identity(row, sample)
    require(row['status'] in ('ok', 'failed') and row['gold'] == gold, 'Arm outcome or labels changed')
    prepared_path, generation_path = folder / 'prepared' / f'{pos:04d}.json', folder / 'generation' / f'{pos:04d}.json'
    prepared = checked(prepared_path, row['prepared_sha256'])
    checked(generation_path, row['generation_sha256'])
    generation = audit_new_generation(generation_path, sample, report, context)
    assert_identity(prepared, sample)
    require(generation['sample'] == sample, 'Arm generation sample changed')
    require(prepared['status'] == row['status'], 'Arm preparation/scoring status differs')
    verify_new_preparation(folder, prepared, generation, sample, gold, context)
    rankings = row['rankings']
    require(set(rankings) == set(STAGES), 'Arm stage rankings incomplete')
    if row['status'] == 'failed':
        require(all(not ranking for ranking in rankings.values()) and generation.get('status') == 'failed'
                and bool(generation.get('generation_error')), 'Infrastructure or empty result cannot become method failure')
    else:
        require(generation.get('status') == 'ok' and not generation.get('generation_error'), 'Scored arm has failed generation')
        require(rankings['AB'] == prepared['ab_order'] and rankings['Max'] == row['base'], 'Saved AB/Max order changed')
        require(all(0 < len(ranking) <= 50 for ranking in rankings.values()), 'Successful stage missing ranking')
        require(set(rankings['AB']) == set(rankings['Max']) == set(rankings['ABC']), 'C changed AB candidates')
        require(rankings['ABC'] == raw_ranking(row), 'ABC differs from frozen raw formula/head boundary')
        ids = prepared['chunk_ids']
        require(set(row['chunk_scores']) == {cid for paths in ids.values() for cid in paths}, 'Scored chunk inventory changed')
        maxima = {name: max(float(row['chunk_scores'][cid]['score']) for cid in ids[name]) for name in prepared['ab_order']}
        require(sorted(prepared['ab_order'], key=lambda name: -maxima[name]) == row['base'], 'Max ranking not reconstructed')
        require([maxima[name] for name in row['base'][:10]] == row['z'], 'Max z values changed')
        require(set(row['joint_scores']) == set(row['base'][:10]) and
                [row['joint_scores'][name]['score'] for name in row['base'][:10]] == row['u'], 'Joint values changed')
        require([prepared['prior'][name] for name in row['base'][:10]] == row['p'], 'Initial-ranking prior changed')
        expected_b = [item['file_path'] if isinstance(item, dict) else item for item in prepared['b_ranking'][:50]]
        require(rankings['B'] == expected_b, 'B ranking differs from new hypothesis retrieval')
    verify_scored_inputs(prepared, {**row, 'partition': 'remaining1794'})
    calculated = {stage: independent_metrics(ranking, gold) for stage, ranking in rankings.items()}
    require(row['metrics_by_method'] == {stage: ranking_metrics(ranking, gold, 10) for stage, ranking in rankings.items()},
            'Saved metrics differ from independent ranking evaluation')
    return {**sample, 'status': row['status'], 'rankings': rankings, 'metrics_by_method': calculated,
            'error': row.get('error') or generation.get('generation_error'),
            'error_type': row.get('error_type') or generation.get('error_type'), 'scored_sha256': sha256_file(path)}


def means(rows, stage):
    return {name: sum(row['metrics_by_method'][stage][name] for row in rows) / len(rows) for name in METRICS} if rows else None


def model_summary(records, expected):
    positions = {row['position'] for row in expected}
    require(len(records) == len({row['position'] for row in records}) and
            {row['position'] for row in records} <= positions, 'Duplicate/unexpected evaluated outcomes')
    require(all(row['status'] in ('ok', 'failed') for row in records), 'Nonterminal outcome cannot count as attempted')
    successes = [row for row in records if row['status'] == 'ok']
    failures = [row for row in records if row['status'] == 'failed']
    pending = len(expected) - len(records)
    return {'status': 'partial' if pending else 'completed', 'selected_samples': len(expected), 'attempted_samples': len(records),
            'successful_samples': len(successes), 'excluded_failed_samples': len(failures), 'pending_samples': pending,
            'denominator': len(successes), 'metrics_by_method': {stage: means(successes, stage) for stage in STAGES},
            'successful_positions': sorted(row['position'] for row in successes),
            'excluded_failures': [{key: row.get(key) for key in (*IDENTITY, 'error_type', 'error')} for row in failures],
            'failure_reasons': dict(Counter(row.get('error') or 'Original upstream failure' for row in failures))}


def paired(rows, reference, expected_positions=None):
    left = {row['position']: row for row in rows if row['status'] == 'ok'}
    right = {row['position']: row for row in reference if row['status'] == 'ok'}
    positions = sorted(set(left) & set(right) & (set(expected_positions) if expected_positions is not None else set(left)))
    result = {'denominator': len(positions), 'positions': positions, 'methods': {}}
    for stage in STAGES:
        a, b = [left[p] for p in positions], [right[p] for p in positions]
        ma, mb = means(a, stage), means(b, stage)
        differences = [x['metrics_by_method'][stage]['MAP@10'] - y['metrics_by_method'][stage]['MAP@10'] for x, y in zip(a, b)]
        result['methods'][stage] = {'arm': ma, 'reference': mb,
            'delta': {name: ma[name] - mb[name] for name in METRICS} if ma else None,
            'AP_wins': sum(value > 1e-12 for value in differences), 'AP_ties': sum(abs(value) <= 1e-12 for value in differences),
            'AP_losses': sum(value < -1e-12 for value in differences)}
    return result


def evaluate(config, selection, data, positions=None):
    root = ROOT / config['output']
    selected = requested_samples(selection, positions)
    contexts = {arm: arm_context(root / arm, config, selection) for arm in config['arms']}
    models = {'qwen3_reference': []} | {arm: [] for arm in config['arms']}
    for sample in selected:
        path = root / 'reference/cases' / f"{sample['position']:04d}.json"
        if path.exists():
            row = checked(path)
            assert_identity(row, sample)
            require(row['gold'] == ast.literal_eval(data[sample['dataset_row']]['updated_files']), 'Imported reference labels changed')
            require(row['reference_protocol_sha256'] == sha256_file(root / 'reference/protocol.json'), 'Imported reference protocol changed')
            require(row['status'] in ('ok', 'failed') and set(row['rankings']) == set(STAGES), 'Imported reference outcome changed')
            require(row['metrics_by_method'] == {stage: independent_metrics(ranking, row['gold'])
                    for stage, ranking in row['rankings'].items()}, 'Imported reference metrics changed')
            models['qwen3_reference'].append(row)
        for arm in config['arms']:
            row = validate_arm_record(root / arm, sample, ast.literal_eval(data[sample['dataset_row']]['updated_files']),
                                      data[sample['dataset_row']]['body'], contexts[arm])
            if row is not None:
                models[arm].append(row)
    dev = set(selection['development_rows'])
    cohorts = {'all2294': selected, 'development500': [r for r in selected if r['dataset_row'] in dev],
               'remaining1794': [r for r in selected if r['dataset_row'] not in dev]}
    report = {'scope': 'smoke' if positions else 'full', 'selection_sha256': selection['selection_sha256'],
        'requested_positions': [r['position'] for r in selected], 'failure_policy': 'Exclude execution failures; valid ranking misses remain',
        'cohort_note': 'Development and all-cohort results are descriptive; remaining1794 is prespecified, not newly blind data',
        'fixed_parameters': {key: config[key] for key in ('alpha', 'anchor_weight', 'packet_weight', 'prior_weight', 'head')},
        'cohorts': {}}
    for name, members in cohorts.items():
        allowed = {r['position'] for r in members}
        rows = {model: [r for r in values if r['position'] in allowed] for model, values in models.items()}
        common = set.intersection(*({r['position'] for r in values if r['status'] == 'ok'} for values in rows.values()))
        report['cohorts'][name] = {'models': {model: model_summary(values, members) for model, values in rows.items()},
            'paired_vs_qwen3': {arm: paired(rows[arm], rows['qwen3_reference']) for arm in config['arms']},
            'all_three_success': {'denominator': len(common), 'positions': sorted(common),
                'models': {model: {stage: means([r for r in values if r['position'] in common], stage) for stage in STAGES}
                           for model, values in rows.items()},
                'paired_vs_qwen3': {arm: paired(rows[arm], rows['qwen3_reference'], common) for arm in config['arms']}}}
    complete = all(model['pending_samples'] == 0 for model in report['cohorts']['all2294']['models'].values())
    report.update(status='completed' if complete else 'partial', is_final=complete and positions is None,
                  updated_at=datetime.now(timezone.utc).isoformat(), implementation_sha256=sha256_file(Path(__file__)))
    destination = root / ('evaluation_smoke' if positions else 'evaluation')
    save(destination / 'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_20261204.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--positions', help='Comma-separated original full-selection positions; or smoke')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-reference', action='store_true')
    action.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    config, selection, data = load_context(ROOT / args.config)
    if args.output:
        config = {**config, 'output': str((ROOT / args.output).resolve())}
    positions = None
    if args.positions == 'smoke':
        positions = [entry['position'] for entry in read(ROOT / config['output'] / 'smoke_selection.json')['samples']]
    elif args.positions:
        positions = [int(value) for value in args.positions.split(',')]
    result = prepare_reference(config, selection, data, positions) if args.prepare_reference else evaluate(config, selection, data, positions)
    print(json.dumps({key: result[key] for key in ('status', 'scope', 'is_final', 'selected_samples', 'successful_samples',
        'excluded_failed_samples', 'pending_samples') if key in result}, ensure_ascii=False), flush=True)
