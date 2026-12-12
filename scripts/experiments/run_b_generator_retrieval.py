"""Full SWE B-generator replacement: cached-code retrieval and frozen raw C.

This independent runner never changes historical inputs or runs generation.
Code vectors are read-only; only new hypothesis queries and new C inputs infer.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import sqlite3
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import collect_files, prepare_report, ranking_metrics
from bug_localization.embeddings import LocalEmbedder, digest
from bug_localization.lightweight_hypothesis import anchors, definitions, normalize, rank_variants
from bug_localization.report_hypothesis import parse_hypothesis
from bug_localization.b_generator_swap import validate_record as validate_generation_record
from bug_localization.snapshot import get_snapshot, sha256_file
from bug_localization.vector import retrieve
from bug_localization.reranking import LocalReranker
from bug_localization.bounded_c import stable_order
from run_recall_paired import CachedVectors, grouped, single_identity
from run_ab_structure_c500 import mixed_ids
from run_bounded_c_full_swe import complete_scores

METHODS = ('B', 'AB', 'Max', 'ABC')
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')
_SUMMARY_RECORDS = {}


def read(path):
    return json.loads(Path(path).read_text())


def path_key(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path.absolute())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def save_sealed(path, value):
    save(path, value)
    temporary = path.with_suffix('.sha256.tmp')
    temporary.write_text(sha256_file(path) + '\n')
    temporary.replace(path.with_suffix('.sha256'))


def sealed(path):
    checksum = path.with_suffix('.sha256')
    if not path.exists() or not checksum.exists():
        return None
    if sha256_file(path) != checksum.read_text().strip():
        raise ValueError('Artifact checksum changed: ' + str(path))
    return read(path)


def same_sample(meta, value):
    if any(value.get(key) != meta[key] for key in IDENTITY):
        raise ValueError('Report identity changed')


def positions_from_argument(value, count):
    if value is None:
        return list(range(1, count + 1))
    positions = [int(item) for item in value.split(',')]
    if not positions or len(set(positions)) != len(positions) or any(not 1 <= p <= count for p in positions):
        raise ValueError('Positions must be unique original full-corpus positions')
    return sorted(positions)


def validate_generation(folder, meta, row):
    path = folder / 'generation' / f"{meta['position']:04d}.json"
    value = sealed(path)
    if value is None:
        raise ValueError('Generation is pending or has no checksum: ' + str(path))
    value = validate_generation_record(path, meta, row['body'], read(folder / 'generation_identity.json'))
    # The generator exposes both the frozen sample and convenient flat identity.
    same_sample(meta, value['sample'])
    for key in ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
        if value.get(key) != meta[key]:
            raise ValueError('Flat generation identity differs')
    identity_path = folder / 'generation_identity.json'
    payload = {'original_report': row['body']}
    if (value['payload'] != payload or value['payload_sha256'] != digest(payload)
            or value['original_report_sha256'] != hashlib.sha256(row['body'].encode()).hexdigest()
            or value['identity_sha256'] != digest(read(identity_path))):
        raise ValueError('Generation payload/model identity changed')
    if value['status'] == 'ok':
        parsed = parse_hypothesis(value['raw'], value['finished'])
        expected_query = '\n'.join(parsed[field] for field in ('context', 'functionality', 'logic'))
        if value['hypothesis'] != parsed or value['query'] != expected_query or value.get('generation_error'):
            raise ValueError('Generated B query differs from the frozen parsed fields')
    elif value['status'] == 'failed':
        if value.get('query') or not value.get('generation_error'):
            raise ValueError('Invalid terminal generation failure')
    else:
        raise ValueError('Unknown generation status')
    return value, sha256_file(path)


def verify_fresh_query(encoder, cache, body):
    """Check actual singleton inference, bypassing both persistent caches."""
    import numpy as np
    expected, info = cache.query(body)
    original_database = encoder.database
    with sqlite3.connect(':memory:') as temporary:
        temporary.execute('CREATE TABLE vectors (key TEXT PRIMARY KEY, data BLOB NOT NULL, checksum TEXT NOT NULL)')
        encoder.database = temporary
        try:
            fresh, actual_info = encoder.query(body)
        finally:
            encoder.database = original_database
    if actual_info != info or not np.array_equal(expected, fresh):
        raise ValueError('Fresh singleton query differs from frozen cached control')
    return {'status': 'passed', 'max_absolute_error': 0.,
            'vector_sha256': hashlib.sha256(expected.astype('<f4').tobytes()).hexdigest()}


def validate_chunks(chunks, original, candidates):
    expected = {row['chunk_id']: row['file_path'] for row in original['chunk_scores']}
    if len(expected) != len(chunks) or {chunk['chunk_id']: chunk['file_path'] for chunk in chunks} != expected:
        raise ValueError('Shared chunks differ from frozen original A')
    paths = {item['file_path'] for item in candidates}
    for chunk in chunks:
        fingerprint = hashlib.sha256(json.dumps([chunk['route'], chunk['file_path'], chunk['parent_id'],
            chunk['start_byte'], chunk['end_byte'], chunk['embedding_text']], ensure_ascii=False).encode()).hexdigest()
        if chunk['chunk_id'] != fingerprint or chunk['file_path'] not in paths or chunk['route'] != 'blagent_ast':
            raise ValueError('Chunk identity/text/path changed')


def prepare_ab(meta, body, gold, original, replacement, documents, chunks, query, symbol_cache, source=None):
    """Rebuild the union-dependent E/pool and A-best/B-fill evidence without labels."""
    a, b = original['ranking'], replacement['ranking']
    if {row['file_path'] for row in a} != {row['file_path'] for row in b}:
        raise ValueError('A/B complete candidate inventories differ')
    union = {row['file_path'] for ranking in (a[:50], b[:50]) for row in ranking}
    by_path = {document['file_path']: document for document in documents}
    symbols = {}
    for path in sorted(union):
        document = by_path[path]
        checksum = document['sha256']
        if checksum not in symbol_cache:
            # Match the frozen regex declaration scanner exactly, including its
            # original UTF-8 replacement semantics (candidate eligibility is unchanged).
            if source is None:
                content = document['content']
            else:
                raw = (source / path).read_bytes()
                if hashlib.sha256(raw).hexdigest() != checksum:
                    raise ValueError('Structure-source content changed')
                content = raw.decode('utf-8', errors='replace')
            symbol_cache[checksum] = definitions(content)
        symbols[path] = symbol_cache[checksum]
    anchor, matches = anchors(body, symbols)
    order = rank_variants(a, b, anchor, [.5], [.5])['score_a0.5_e0.5']
    an, bn = normalize(a), normalize(b)
    prior = {path: .5 * an[path] + .5 * bn[path] + .5 * anchor[path] for path in order}
    chunk_ids = mixed_ids(order, a, b)
    lookup = {chunk['chunk_id']: chunk for chunk in chunks}
    selected = []
    for path in order:
        for cid in chunk_ids[path]:
            chunk = lookup[cid]
            if chunk['file_path'] != path:
                raise ValueError('Selected evidence belongs to another file')
            selected.append({key: chunk[key] for key in ('chunk_id', 'file_path', 'embedding_text', 'start_line', 'end_line')})
    return {**meta, 'status': 'ok', 'mode': 'incremental', 'gold': gold, 'query': query,
            'a_ranking': a, 'b_ranking': b, 'anchor': anchor, 'anchor_matches': matches,
            'ab_order': order, 'prior': prior, 'chunk_ids': chunk_ids, 'documents': selected,
            'cached_chunk_scores': {}, 'cached_joint_scores': {},
            'missing_gold': sorted(set(gold) - by_path.keys())}


def finish_rankings(prepared, scores):
    if prepared['status'] != 'ok':
        return {method: [] for method in METHODS}
    order = stable_order(scores['z'], scores['u'], scores['p'], 'raw')
    head = len(order)
    return {'B': [row['file_path'] for row in prepared['b_ranking'][:50]],
            'AB': prepared['ab_order'], 'Max': scores['base'],
            'ABC': [scores['base'][int(i)] for i in order] + scores['base'][head:]}


def source_result(recall, record):
    path = recall / record['result_file']
    if sha256_file(path) != record['result_sha256']:
        raise ValueError('Frozen A retrieval artifact changed')
    result = read(path)
    same_sample(record, result)
    return result


def context(config_path, output, arm):
    from datasets import load_from_disk
    cfg = read(config_path)
    if arm not in cfg['arms']:
        raise ValueError('Unknown replacement model')
    if tuple(cfg[k] for k in ('expected_samples', 'alpha', 'anchor_weight', 'packet_weight', 'prior_weight', 'head')) != (2294, .5, .5, .25, 4., 10):
        raise ValueError('Frozen full-corpus raw recipe changed')
    recall = ROOT / cfg['reference_recall']
    selection = read(ROOT / cfg['selection'])
    reference_selection = read(recall / 'selection.json')
    if selection != reference_selection or digest(selection['samples']) != selection['selection_sha256']:
        raise ValueError('Use the unchanged full2294 reference selection')
    if len(selection['samples']) != 2294 or [m['dataset_row'] for m in selection['samples']] != list(range(2294)):
        raise ValueError('Require all2294 in original order')
    rows = load_from_disk(str(ROOT / 'datasets' / cfg['dataset']))[cfg['split']]
    if len(rows) != 2294:
        raise ValueError('Dataset size changed')
    metadata = ROOT / 'datasets' / cfg['dataset'] / cfg['split'] / 'dataset_info.json'
    if sha256_file(metadata) != selection['dataset_metadata_sha256']:
        raise ValueError('Dataset metadata changed')
    for meta, row in zip(selection['samples'], rows):
        if (row['repo_name'], row['issue_id'], row['before_fix_sha']) != tuple(meta[k] for k in ('repository', 'issue_id', 'before_fix_sha')):
            raise ValueError('Dataset identity changed')
        if (hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest() != meta['query_sha256']
                or hashlib.sha256(str(row['updated_files']).encode()).hexdigest() != meta['labels_sha256']):
            raise ValueError('Dataset query/labels changed')
    reference = read(recall / 'protocol.json')
    semantic = read(ROOT / cfg['semantic_config'])
    if reference['semantic'] != semantic or (semantic['max_tokens'], semantic['prefix_max_tokens'], semantic['ast_max_chars'], semantic['file_aggregation']) != (512, 64, 1500, 'max'):
        raise ValueError('Embedding/chunk settings differ from original A/B')
    if read(recall / 'verification.json')['status'] != 'passed':
        raise ValueError('Reference retrieval is not audited')
    raw = ROOT / cfg['reference_raw']
    raw_protocol = read(raw / 'protocol.json')
    if read(raw / 'verification.json')['status'] != 'passed':
        raise ValueError('Reference raw C is not audited')
    reranker = read(ROOT / cfg['reranker_config'])
    if (reranker != raw_protocol['max_config'] or raw_protocol['joint_config'] != reranker | {'max_tokens': 4096, 'batch_size': 8}
            or reranker['model_path'] != 'models/Qwen3-Reranker-0.6B'):
        raise ValueError('Require the original pretrained0.6B raw scorer, not a current/distilled alias')
    folder = output / arm
    identity_path = folder / 'generation_identity.json'
    generation_identity = read(identity_path)
    sources = [config_path, ROOT / cfg['selection'], output / 'experiment_plan.json', identity_path,
               recall / 'protocol.json', recall / 'paired_protocol.json', recall / 'S0/samples.json',
               recall / 'verification.json', raw / 'protocol.json', raw / 'verification.json',
               ROOT / cfg['semantic_config'], ROOT / cfg['reranker_config']]
    code = [Path(__file__), *(ROOT / 'src/bug_localization' / (name + '.py') for name in (
            'embeddings', 'model_files', 'vector', 'aggregation', 'bm25', 'batch', 'snapshot',
            'lightweight_hypothesis', 'reranking', 'evidence_packets', 'bounded_c', 'report_hypothesis', 'b_generator_swap')),
            *(ROOT / 'scripts/experiments' / (name + '.py') for name in (
            'run_recall_paired', 'run_recall_full', 'run_direct_hypothesis', 'run_ab_structure_c500', 'run_bounded_c_full_swe'))]
    protocol = {'arm': arm, 'config': cfg, 'selection_sha256': selection['selection_sha256'],
                'generation_identity_sha256': digest(generation_identity),
                'code_sha256': {path_key(p): sha256_file(p) for p in code},
                'source_sha256': {path_key(p): sha256_file(p) for p in sources},
                'semantic': semantic, 'base': reference['base'],
                'code_embedding_identity': reference['embedding']['identity'],
                'query_embedding_identity': single_identity(reference),
                'max_config': reranker, 'joint_config': raw_protocol['joint_config'],
                'model_identity': raw_protocol['model_identity'],
                'formula': '.75z+.25u+4p on each replacement Max top10; keep its Max tail',
                'C_score_policy': 'Fresh original0.6B inference for every replacement selected chunk and head packet; no old selected-pool reuse',
                'failure_policy': 'Generation method failures propagate; integrity/infrastructure/new scorer faults stop pending'}
    path = folder / 'downstream_protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Downstream frozen protocol changed')
    save(path, protocol)
    a_records = read(recall / 'S0/samples.json')
    if len(a_records) != 2294 or any(record['status'] != 'ok' for record in a_records):
        raise ValueError('Original A must contain all2294 successful reports')
    for meta, record in zip(selection['samples'], a_records):
        same_sample(meta, record)
    return cfg, protocol, selection, rows, a_records


def summary(folder, stage, positions, new_item=None):
    key = (str(folder), stage, tuple(positions))
    initializing = key not in _SUMMARY_RECORDS
    if initializing:
        _SUMMARY_RECORDS[key] = {}
        items = [sealed(folder / ('prepared' if stage == 'retrieve' else 'scored') / f'{position:04d}.json') for position in positions]
    else:
        items = [new_item] if new_item is not None else []
    for item in items:
        if item is None:
            continue
        record = {key: item[key] for key in IDENTITY}
        record['status'] = item['status']
        if item['status'] == 'ok':
            metric = (ranking_metrics(item['ab_order'], item['gold'], 10) if stage == 'retrieve'
                      else item['metrics_by_method']['ABC'])
            record.update(metrics=metric, missing_gold=item['missing_gold'])
        else:
            record.update(error_type=item.get('error_type', 'GenerationError'), error=item['error'])
        record['elapsed_seconds'] = item.get('elapsed_seconds', 0)
        _SUMMARY_RECORDS[key][record['position']] = record
    records = sorted(_SUMMARY_RECORDS[key].values(), key=lambda item: item['position'])
    value = aggregate_results(records, 10, len(positions))
    value.update(stage=stage, positions=positions, metrics_scope='AB initial ranking' if stage == 'retrieve' else 'raw ABC',
                 reporting_policy='Final comparison reports success-only and common-success subsets separately; all attempts remain recorded')
    destination = folder / ('retrieval' if stage == 'retrieve' else 'score')
    save(destination / 'samples.json', records)
    save(destination / 'summary.json', value)
    return value


def verify_resumed(item, meta, protocol_sha, generation_sha, a_record=None):
    same_sample(meta, item)
    if item['protocol_sha256'] != protocol_sha or item['generation_sha256'] != generation_sha:
        raise ValueError('Saved downstream generation/protocol binding changed')
    if a_record is not None and item['a_result_sha256'] != a_record['result_sha256']:
        raise ValueError('Saved original-A binding changed')


def validate_query_vector(saved, generation, identity, query_cache=None):
    import numpy as np
    if saved['query'] != generation['query'] or saved['embedding_identity'] != identity:
        raise ValueError('Saved query text or encoder identity changed')
    vector = np.asarray(saved['vector'], dtype='<f4')
    if (vector.shape != (identity['dimension'],) or not np.isfinite(vector).all()
            or abs(np.linalg.norm(vector) - 1) > 1e-3
            or hashlib.sha256(vector.tobytes()).hexdigest() != saved['vector_sha256']):
        raise ValueError('Saved query vector changed')
    if query_cache is not None:
        # Recompute truncation/token metadata without another model call.
        proxy = SimpleNamespace(config=query_cache.config, tokenizer=query_cache.tokenizer,
                                encode=lambda texts: np.stack([vector]))
        _, info = LocalEmbedder.query(proxy, generation['query'])
        if info != saved['query_info']:
            raise ValueError('Saved query tokenizer input changed')
    return vector


def verify_prepared_lineage(folder, prepared, generation, query_identity, query_cache=None):
    if prepared['status'] != 'ok':
        if generation['status'] != 'failed':
            raise ValueError('Saved retrieval failure lacks terminal generation failure')
        return
    if generation['status'] != 'ok':
        raise ValueError('Saved retrieval requires successful generation')
    for key, checksum in prepared['source_hashes'].items():
        if sha256_file(ROOT / key) != checksum:
            raise ValueError('Saved source/chunk asset changed: ' + key)
    result_path = folder / prepared['b_result_file']
    result = sealed(result_path)
    if result is None or sha256_file(result_path) != prepared['b_result_sha256']:
        raise ValueError('Saved B ranking changed')
    verify_resumed(result, prepared, prepared['protocol_sha256'], prepared['generation_sha256'])
    if result['query'] != generation['query'] or result['ranking'] != prepared['b_ranking']:
        raise ValueError('Prepared B ranking or query differs from retrieval')
    qpath = folder / 'query_vectors' / f"{prepared['position']:04d}.json"
    qsaved = sealed(qpath)
    if qsaved is None or sha256_file(qpath) != result['query_vector_sha256']:
        raise ValueError('Saved B query-vector binding changed')
    verify_resumed(qsaved, prepared, prepared['protocol_sha256'], prepared['generation_sha256'])
    validate_query_vector(qsaved, generation, query_identity, query_cache)
    if qsaved['query_info'] != result['query_info']:
        raise ValueError('Saved B tokenizer metadata differs from retrieval')


def run_retrieve(config_path, output, arm, requested_positions):
    import numpy as np
    from elasticsearch import Elasticsearch
    cfg, protocol, selection, rows, a_records = context(config_path, output, arm)
    positions = positions_from_argument(requested_positions, len(rows))
    folder, recall = output / arm, ROOT / cfg['reference_recall']
    protocol_sha = sha256_file(folder / 'downstream_protocol.json')
    semantic = protocol['semantic']
    with ExitStack() as stack:
        lock = stack.enter_context((folder / 'downstream.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = CachedVectors(semantic, protocol['code_embedding_identity'])
        query_cache = CachedVectors({**semantic, 'gpu_count': 1}, protocol['query_embedding_identity'])
        stack.callback(code.close)
        stack.callback(query_cache.close)
        encoder = None
        client = stack.enter_context(Elasticsearch(protocol['base']['endpoint'], request_timeout=120))
        info = client.info()
        if info['cluster_name'] != protocol['base']['cluster_name'] or info['version']['number'] != '9.5.5':
            raise ValueError('Require the exact original Elasticsearch9.5.5 backend/cluster')
        symbol_cache = {}
        active = [selection['samples'][position - 1] for position in positions]
        pending = []
        summary(folder, 'retrieve', positions)
        for meta in active:
            row = rows[meta['dataset_row']]
            generation, generation_sha = validate_generation(folder, meta, row)
            path = folder / 'prepared' / f"{meta['position']:04d}.json"
            previous = sealed(path)
            if previous is not None:
                verify_resumed(previous, meta, protocol_sha, generation_sha, a_records[meta['dataset_row']])
                verify_prepared_lineage(folder, previous, generation, protocol['query_embedding_identity'], query_cache)
                continue
            pending.append(meta)
        for group in grouped(pending):
            group_ok = []
            for meta in group:
                row = rows[meta['dataset_row']]
                generation, generation_sha = validate_generation(folder, meta, row)
                if generation['status'] == 'failed':
                    _, gold, _ = prepare_report(row, {**protocol['base'], 'repository': row['repo_name'], 'issue_id': row['issue_id']})
                    item = {**meta, 'status': 'failed', 'gold': gold, 'error_type': 'GenerationError',
                            'error': generation['generation_error'], 'generation_sha256': generation_sha,
                            'protocol_sha256': protocol_sha, 'a_result_sha256': a_records[meta['dataset_row']]['result_sha256'],
                            'ab_order': [], 'documents': [], 'elapsed_seconds': 0.}
                    save_sealed(folder / 'prepared' / f"{meta['position']:04d}.json", item)
                    summary(folder, 'retrieve', positions, item)
                else:
                    group_ok.append(meta)
            if not group_ok:
                continue
            first = group_ok[0]
            snapshot_path = ROOT / 'repos' / first['repository'] / first['before_fix_sha'] / 'snapshot.json'
            if not snapshot_path.exists():
                raise ValueError('Shared source snapshot missing; network download is forbidden')
            source, manifest = get_snapshot(ROOT, first['repository'], first['before_fix_sha'])
            documents, skipped = collect_files(source, manifest, protocol['base'])
            candidates = [{'file_path': document['file_path'], 'sha256': document['sha256']} for document in documents]
            assets = recall / a_records[first['dataset_row']]['assets']
            reference_inventory = read(assets / 'candidates.json')
            if reference_inventory != {'files': candidates, 'skipped': skipped}:
                raise ValueError('Candidate inventory differs from frozen A')
            chunks = read(assets / 'chunks.json')
            reference_a = source_result(recall, a_records[first['dataset_row']])
            validate_chunks(chunks, reference_a, candidates)
            vectors = code.encode([chunk['embedding_text'] for chunk in chunks])
            identity = {'repository': first['repository'], 'commit': first['before_fix_sha'],
                        'route': 'blagent_ast', 'model_fingerprint': code.fingerprint,
                        'b_generator_swap': digest(str(folder.resolve()))}
            fingerprint = digest({'identity': identity, 'chunks': [chunk['chunk_id'] for chunk in chunks],
                                  'vectors_sha256': hashlib.sha256(vectors.astype('<f4').tobytes()).hexdigest()})
            index = 'bl-vector-blagent_ast-' + first['before_fix_sha'][:12] + '-' + fingerprint[:16]
            try:
                control_path = folder / 'retrieval' / 'controls' / (first['repository'].replace('/', '__') + '.json')
                if not control_path.exists():
                    _, _, body = prepare_report(rows[first['dataset_row']], {**protocol['base'],
                        'repository': first['repository'], 'issue_id': first['issue_id']})
                    vector, query_info = code.query(body)
                    control = retrieve(client, documents, chunks, vectors, vector, identity, 'max', semantic['aggregation_temperature'])
                    expected, actual = reference_a['ranking'], control['ranking']
                    if query_info != reference_a['query_info']:
                        raise ValueError('Same-backend original-A control changed normalized query/token metadata')
                    if [(r['file_path'], r['top_chunk_ids']) for r in actual] != [(r['file_path'], r['top_chunk_ids']) for r in expected]:
                        raise ValueError('Same-backend original-A control changed ranking/evidence')
                    maximum = max(abs(a['score'] - b['score']) for a, b in zip(actual, expected))
                    if maximum > 2e-5:
                        raise ValueError('Same-backend original-A control changed scores')
                    save_sealed(control_path, {'sample': first, 'status': 'passed', 'max_file_score_error': maximum,
                                             'a_result_sha256': a_records[first['dataset_row']]['result_sha256'],
                                             'backend': dict(info), 'protocol_sha256': protocol_sha})
                else:
                    control = sealed(control_path)
                    if control is None or control['protocol_sha256'] != protocol_sha or control['status'] != 'passed':
                        raise ValueError('Invalid saved same-backend original-A control')
                for meta in group_ok:
                    start = time.monotonic()
                    row = rows[meta['dataset_row']]
                    generation, generation_sha = validate_generation(folder, meta, row)
                    original = source_result(recall, a_records[meta['dataset_row']])
                    validate_chunks(chunks, original, candidates)
                    _, gold, body = prepare_report(row, {**protocol['base'], 'repository': row['repo_name'], 'issue_id': row['issue_id']})
                    if original['ground_truth'] != gold or original['candidate_fingerprint'] != digest(candidates):
                        raise ValueError('Original query source/gold/candidates changed')
                    qpath = folder / 'query_vectors' / f"{meta['position']:04d}.json"
                    qsaved = sealed(qpath)
                    if qsaved is not None:
                        verify_resumed(qsaved, meta, protocol_sha, generation_sha)
                        vector = validate_query_vector(qsaved, generation, protocol['query_embedding_identity'], query_cache)
                        query_info = qsaved['query_info']
                    else:
                        from run_recall_paired import CacheMiss
                        try:
                            vector, query_info = query_cache.query(generation['query'])
                        except CacheMiss:
                            if encoder is None:
                                encoder = LocalEmbedder(ROOT, {**semantic, 'gpu_count': 1})
                                stack.callback(encoder.close)
                                if encoder.identity != protocol['query_embedding_identity']:
                                    raise ValueError('New-query encoder differs from frozen singleton identity')
                                control_row = read(recall / 'paired_protocol.json')['compatibility'][0]['dataset_row']
                                control_meta = selection['samples'][control_row]
                                _, _, control_body = prepare_report(rows[control_row], {**protocol['base'],
                                    'repository': control_meta['repository'], 'issue_id': control_meta['issue_id']})
                                fresh_control = verify_fresh_query(encoder, query_cache, control_body)
                                save_sealed(folder / 'retrieval/fresh_query_control.json', {**fresh_control,
                                    'sample': control_meta, 'protocol_sha256': protocol_sha,
                                    'physical_gpu': cfg['arms'][arm]['physical_gpu']})
                            vector, query_info = encoder.query(generation['query'])
                        qsaved = {**meta, 'protocol_sha256': protocol_sha, 'generation_sha256': generation_sha,
                                  'query': generation['query'], 'query_info': query_info,
                                  'embedding_identity': protocol['query_embedding_identity'], 'vector': vector.tolist(),
                                  'vector_sha256': hashlib.sha256(vector.astype('<f4').tobytes()).hexdigest()}
                        save_sealed(qpath, qsaved)
                    if vector.shape != (1024,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 1e-3:
                        raise ValueError('Invalid new B query vector')
                    result = retrieve(client, documents, chunks, vectors, vector, identity, 'max', semantic['aggregation_temperature'])
                    result.update(**meta, status='ok', query=generation['query'], query_info=query_info, ground_truth=gold,
                                  generation_sha256=generation_sha, protocol_sha256=protocol_sha,
                                  candidate_fingerprint=digest(candidates), query_vector_sha256=sha256_file(qpath))
                    result_path = folder / 'retrieval' / 'cases' / f"{meta['position']:04d}" / 'result.json'
                    save_sealed(result_path, result)
                    prefix = 'Instruct: ' + semantic['query_instruction'] + '\nQuery: '
                    original_query = original['query_info']['embedding_text']
                    if not original_query.startswith(prefix):
                        raise ValueError('Original query wrapper changed')
                    prepared = prepare_ab(meta, body, gold, original, result, documents, chunks,
                                          original_query[len(prefix):], symbol_cache, source=source)
                    prepared.update(protocol_sha256=protocol_sha, generation_sha256=generation_sha,
                                    a_result_sha256=a_records[meta['dataset_row']]['result_sha256'],
                                    b_result_file=result_path.relative_to(folder).as_posix(), b_result_sha256=sha256_file(result_path),
                                    source_hashes={str(path.relative_to(ROOT)): sha256_file(path) for path in
                                                   (snapshot_path, assets / 'candidates.json', assets / 'chunks.json')},
                                    elapsed_seconds=time.monotonic() - start)
                    save_sealed(folder / 'prepared' / f"{meta['position']:04d}.json", prepared)
                    summary(folder, 'retrieve', positions, prepared)
                    print(f"retrieve {arm} {meta['position']}/2294", flush=True)
            finally:
                if client.indices.exists(index=index):
                    ownership = client.indices.get_mapping(index=index)[index]['mappings'].get('_meta', {})
                    if ownership.get('fingerprint') != fingerprint or ownership.get('b_generator_swap') != identity['b_generator_swap']:
                        raise ValueError('Refusing cleanup of a foreign index')
                    client.indices.delete(index=index)
    return summary(folder, 'retrieve', positions)


def run_score(config_path, output, arm, requested_positions):
    cfg, protocol, selection, rows, a_records = context(config_path, output, arm)
    positions = positions_from_argument(requested_positions, len(rows))
    folder = output / arm
    protocol_sha = sha256_file(folder / 'downstream_protocol.json')
    with (folder / 'downstream.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = None

        def infer(query, documents, settings):
            nonlocal model
            if model is None:
                model = LocalReranker(ROOT, settings)
                if model.identity != protocol['model_identity']:
                    raise ValueError('Original pretrained0.6B scorer identity changed')
                save(folder / 'score/model_identity.json', model.identity)
            model.config = settings
            return model.score(query, documents)

        summary(folder, 'score', positions)
        for position in positions:
            meta = selection['samples'][position - 1]
            generation, generation_sha = validate_generation(folder, meta, rows[meta['dataset_row']])
            path = folder / 'prepared' / f'{position:04d}.json'
            prepared = sealed(path)
            if prepared is None:
                raise ValueError('Retrieval is pending for position ' + str(position))
            verify_resumed(prepared, meta, protocol_sha, generation_sha, a_records[meta['dataset_row']])
            verify_prepared_lineage(folder, prepared, generation, protocol['query_embedding_identity'])
            target = folder / 'scored' / f'{position:04d}.json'
            previous = sealed(target)
            if previous is not None:
                verify_resumed(previous, meta, protocol_sha, generation_sha)
                if previous['prepared_sha256'] != sha256_file(path):
                    raise ValueError('Saved C scores bind different prepared evidence')
                continue
            start = time.monotonic()
            scores = complete_scores(prepared, infer, protocol['max_config'], protocol['joint_config'])
            rankings = finish_rankings(prepared, scores)
            result = {**meta, 'status': prepared['status'], 'gold': prepared['gold'], 'query': prepared.get('query'),
                      'ab_order': prepared['ab_order'], **scores, 'rankings': rankings,
                      'metrics_by_method': {method: ranking_metrics(ranking, prepared['gold'], 10) for method, ranking in rankings.items()},
                      'prepared_sha256': sha256_file(path), 'generation_sha256': generation_sha,
                      'protocol_sha256': protocol_sha, 'missing_gold': prepared.get('missing_gold', []),
                      'elapsed_seconds': time.monotonic() - start}
            if prepared['status'] == 'failed':
                result.update(error_type=prepared['error_type'], error=prepared['error'])
            save_sealed(target, result)
            summary(folder, 'score', positions, result)
            print(f'score {arm} {position}/2294', flush=True)
    return summary(folder, 'score', positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_20261204.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/b_generator_swap/20261204_v1')
    parser.add_argument('--stage', choices=('retrieve', 'score'), required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--positions')
    args = parser.parse_args()
    cfg = read(args.config)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(cfg['arms'][args.model]['physical_gpu']):
        raise ValueError('Expose only the configured physical GPU for this arm')
    output = args.output.absolute()
    try:
        result = (run_retrieve if args.stage == 'retrieve' else run_score)(args.config.absolute(), output, args.model, args.positions)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as error:
        save(output / args.model / args.stage / 'interruption.json',
             {'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
              'state': 'pending; no synthetic failure written'})
        raise


if __name__ == '__main__':
    main()
