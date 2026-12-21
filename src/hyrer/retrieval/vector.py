"""Local exact cosine, legacy Elasticsearch retrieval and fixed report selection."""

import csv

import hashlib

from datetime import datetime, timedelta, timezone

from importlib.metadata import version

import json

from pathlib import Path

import time

import traceback

from hyrer.data.batch import aggregate_results, select_samples, write_checkpoints, write_json

from hyrer.retrieval import EXACT_BACKEND
from hyrer.retrieval.aggregation import AGGREGATIONS, aggregate_chunk_scores, validate_temperature

from hyrer.retrieval.bm25 import collect_files, prepare_report, ranking_metrics, validate_config

from hyrer.retrieval.ast_chunking import RoutingChunkCache

from hyrer.retrieval.languages import grammar_versions, language_for_path, parser_for_language, validate_language_config

from hyrer.retrieval.embeddings import LocalEmbedder, digest

from hyrer.data.snapshot import get_snapshot, sha256_file

from hyrer.retrieval.parallel_chunking import create_pool, chunk_documents




def select_reports(project, config, base, *, max_samples=50):
    from datasets import load_from_disk

    if type(max_samples) is not int or not 1 <= max_samples <= 5000:
        raise ValueError('max_samples must be an integer in [1, 5000]')
    if max_samples > 50 and not config.get('selection_manifest'):
        raise ValueError('Large selections require a frozen selection manifest')
    data = load_from_disk(str(project / 'datasets' / base['dataset']))[base['split']]
    metadata_path = project / 'datasets' / base['dataset'] / base['split'] / 'dataset_info.json'
    metadata_hash = sha256_file(metadata_path)
    reference = None
    if config.get('selection_manifest'):
        path = Path(config['selection_manifest'])
        reference = json.loads((path if path.is_absolute() else project / path).read_text(encoding='utf-8'))
        if reference['dataset_metadata_sha256'] != metadata_hash:
            raise ValueError('Dataset metadata differs from the selected baseline manifest')
        selected = []
        for position, entry in enumerate(reference['samples'], 1):
            if entry['position'] != position:
                raise ValueError('Selection positions must be sequential')
            selected.append({'dataset_row': entry['dataset_row'], 'report': data[entry['dataset_row']]})
        if not 1 <= len(selected) <= max_samples:
            raise ValueError(f'Selection must contain 1-{max_samples} samples')
    else:
        selected = select_samples(data, config['repositories'], config['limit'])
    manifest = []
    seen = set()
    for position, sample in enumerate(selected, 1):
        row = sample['report']
        key = row['repo_name'], row['issue_id']
        if key in seen:
            raise ValueError('Duplicate reports in semantic selection')
        seen.add(key)
        manifest.append({'position': position, 'dataset_row': sample['dataset_row'],
                         'repository': row['repo_name'], 'issue_id': row['issue_id'],
                         'before_fix_sha': row.get('before_fix_sha'),
                         'query_sha256': hashlib.sha256(json.dumps({field: row.get(field) for field in base['query_fields']}, sort_keys=True).encode()).hexdigest(),
                         # Match the existing BM25 selection-manifest convention exactly.
                         'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()})
    # Existing BM25 uses json.dumps defaults (ASCII escapes); report fields here
    # are ASCII in the selection manifest, so the fingerprints are identical.
    selection_hash = digest(manifest)
    if reference and (manifest != reference['samples'] or selection_hash != reference['selection_sha256']):
        raise ValueError('Reports, queries or ground truth changed since the baseline run')
    return selected, {'dataset_metadata_sha256': metadata_hash, 'selection_sha256': selection_hash,
                      'selection_rule': 'Pinned baseline manifest' if reference else 'First matching records in original dataset order; no outcome filtering',
                      'samples': manifest}


class ExactCosineIndex:
    """One row-wise NumPy implementation for both cached vectors and live queries."""

    def __init__(self, vectors):
        import numpy as np

        matrix = np.asarray(vectors, dtype=np.float64, order='C')
        if matrix.ndim != 2 or not all(matrix.shape) or not np.isfinite(matrix).all():
            raise ValueError('Invalid document vectors for exact cosine retrieval')
        self.matrix = matrix
        self.norms = np.sqrt(np.einsum('ij,ij->i', matrix, matrix, optimize=False))
        if not np.isfinite(self.norms).all() or np.any(self.norms <= 0):
            raise ValueError('Invalid document norm in exact cosine retrieval')

    def score(self, query_vector):
        import numpy as np

        query = np.asarray(query_vector, dtype=np.float64, order='C')
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError('Invalid query vector for exact cosine retrieval')
        norm = np.sqrt(np.einsum('i,i->', query, query, optimize=False))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid query norm in exact cosine retrieval')
        # BLAS GEMV can reduce the last rows differently and split exact ties.
        dots = np.einsum('ij,j->i', self.matrix, query, optimize=False)
        return (dots / (self.norms * norm)).tolist()


def retrieve_exact(documents, chunks, vectors, query_vector,
                   file_aggregation='max', temperature=0.1):
    """Expose the local scorer in the same result format as legacy vector retrieval."""
    if not chunks or len(vectors) != len(chunks):
        raise ValueError('Expected one vector per chunk in a nonempty inventory')
    raw_scores = ExactCosineIndex(vectors).score(query_vector)
    chunk_scores = [{'file_path': chunk['file_path'], 'chunk_id': chunk['chunk_id'],
                     'cosine_similarity': score}
                    for chunk, score in zip(chunks, raw_scores, strict=True)]
    rankings = aggregate_chunk_scores(chunk_scores, temperature)
    if file_aggregation not in rankings:
        raise ValueError('Unknown file aggregation: ' + str(file_aggregation))
    chunk_lookup = {chunk['chunk_id']: chunk for chunk in chunks}
    ranking = [{**item, 'score': item['score'] + 1.0, 'aggregated_similarity': item['score'],
                'cosine_similarity': item['best_chunk_similarity'],
                'best_chunk_start_line': chunk_lookup[item['best_chunk_id']]['start_line'],
                'best_chunk_end_line': chunk_lookup[item['best_chunk_id']]['end_line']}
               for item in rankings[file_aggregation]]
    paths = {doc['file_path'] for doc in documents}
    if len(ranking) != len(paths) or {r['file_path'] for r in ranking} != paths:
        raise ValueError('Exact file aggregation lost candidate files')
    return {'indexed_chunks': len(chunks), 'ranking': ranking,
            'file_aggregation': file_aggregation, 'aggregation_temperature': temperature,
            'aggregations': {method: {'ranking': rankings[method]} for method in AGGREGATIONS},
            'chunk_scores': chunk_scores, 'chunk_scores_sha256': digest(chunk_scores),
            'score_definition': 'score = 1 + S(f); aggregations.*.ranking exposes unshifted S(f)',
            'retrieval': EXACT_BACKEND}


def retrieve(client, documents, chunks, vectors, query_vector, identity,
             file_aggregation='max', temperature=0.1):
    """Score every chunk once in ES, then compare three file aggregations."""
    import numpy as np
    from elasticsearch import helpers

    vector_checksum = hashlib.sha256(vectors.astype('<f4').tobytes()).hexdigest()
    fingerprint = digest({'identity': identity, 'chunks': [c['chunk_id'] for c in chunks],
                          'vectors_sha256': vector_checksum})
    index = 'bl-vector-' + identity['route'] + '-' + identity['commit'][:12] + '-' + fingerprint[:16]
    ownership = {'project': 'bug-localization', 'fingerprint': fingerprint, **identity}
    definition = {'settings': {'number_of_shards': 1, 'number_of_replicas': 0},
                  'mappings': {'dynamic': 'strict', '_meta': ownership, 'properties': {
                      'file_path': {'type': 'keyword'}, 'chunk_id': {'type': 'keyword'},
                      'record': {'type': 'object', 'enabled': False},
                      'embedding': {'type': 'dense_vector', 'dims': vectors.shape[1], 'index': False}}}}
    if client.indices.exists(index=index):
        if client.indices.get_mapping(index=index)[index]['mappings'].get('_meta') != ownership:
            raise ValueError('Vector index ownership mismatch')
    else:
        client.indices.create(index=index, **definition)
    count = client.count(index=index)['count']
    reused = count == len(chunks)
    if count < len(chunks):
        helpers.bulk(client, ({'_index': index, '_id': chunk['chunk_id'], '_source': {
            'file_path': chunk['file_path'], 'chunk_id': chunk['chunk_id'], 'record': chunk,
            'embedding': vector.tolist()}} for chunk, vector in zip(chunks, vectors)),
                     chunk_size=100, max_chunk_bytes=5 * 1024 * 1024)
        client.indices.refresh(index=index)
    if client.count(index=index)['count'] != len(chunks):
        raise ValueError('Vector index document count mismatch')
    chunk_scores = read_chunk_scores(client, index, chunks, query_vector)
    rankings = aggregate_chunk_scores(chunk_scores, temperature)
    if file_aggregation not in rankings:
        raise ValueError('Unknown file aggregation: ' + str(file_aggregation))
    chunk_lookup = {chunk['chunk_id']: chunk for chunk in chunks}
    # Retain the existing +1 public score offset, including for Max. The
    # nested aggregation rankings always expose S(f) itself with no offset.
    ranking = [{**item, 'score': item['score'] + 1.0, 'aggregated_similarity': item['score'],
                'cosine_similarity': item['best_chunk_similarity'],
                'best_chunk_start_line': chunk_lookup[item['best_chunk_id']]['start_line'],
                'best_chunk_end_line': chunk_lookup[item['best_chunk_id']]['end_line']}
               for item in rankings[file_aggregation]]
    paths = {doc['file_path'] for doc in documents}
    if len(ranking) != len(paths) or {r['file_path'] for r in ranking} != paths:
        raise ValueError('ES file collapse lost candidate files')
    # Verify EVERY ES chunk score locally. The three rankings above use only
    # the common ES scores; these NumPy calculations never change rankings.
    scores = (vectors @ query_vector) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector))
    error = max(abs(row['cosine_similarity'] - float(score)) for row, score in zip(chunk_scores, scores))
    if error > 2e-5:
        raise ValueError(f'ES cosine scores differ from independent calculations: {error}')
    local_rows = [{**row, 'cosine_similarity': float(score)} for row, score in zip(chunk_scores, scores)]
    local_rankings = aggregate_chunk_scores(local_rows, temperature)
    checks = {}
    for method in AGGREGATIONS:
        expected = {item['file_path']: item['score'] for item in local_rankings[method]}
        file_error = max(abs(item['score'] - expected[item['file_path']]) for item in rankings[method])
        if file_error > 2e-5:
            raise ValueError('File aggregation differs from local cosine calculations: ' + method)
        checks[method] = {'max_file_score_error': file_error,
                         'top_10_matches_local_order': [r['file_path'] for r in rankings[method][:10]] ==
                                                      [r['file_path'] for r in local_rankings[method][:10]]}
    return {'index': index, 'index_reused': reused, 'index_fingerprint': fingerprint,
            'indexed_chunks': len(chunks), 'ranking': ranking,
            'file_aggregation': file_aggregation, 'aggregation_temperature': temperature,
            'aggregations': {method: {'ranking': rankings[method]} for method in AGGREGATIONS},
            'chunk_scores': chunk_scores, 'chunk_scores_sha256': digest(chunk_scores),
            'verification': {'max_cosine_error': error, 'all_chunk_scores_verified': True,
                             'all_file_scores_verified': True, 'aggregations': checks,
                             'same_chunk_scores_for_all_aggregations': True,
                             'top_10_matches_local_order': checks[file_aggregation]['top_10_matches_local_order']},
            'score_definition': 'score = 1 + S(f); aggregations.*.ranking exposes unshifted S(f)',
            'retrieval': 'Elasticsearch exact script_score for every chunk; complete file rankings'}

def read_chunk_scores(client, index, chunks, query_vector):
    """Scroll the full scored inventory, rejecting missing/extra/duplicate IDs."""
    from elasticsearch import helpers

    expected = {chunk['chunk_id']: chunk['file_path'] for chunk in chunks}
    if len(expected) != len(chunks):
        raise ValueError('Duplicate chunk IDs before scoring')
    scored = {}
    query = {'query': {'script_score': {'query': {'match_all': {}}, 'script': {
        'source': "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
        'params': {'query_vector': query_vector.tolist()}}}},
        '_source': ['file_path', 'chunk_id'], 'track_scores': True}
    for hit in helpers.scan(client, index=index, query=query, size=1000, scroll='5m',
                            request_timeout=120):
        row = hit['_source']
        chunk_id = row['chunk_id']
        if chunk_id not in expected or chunk_id in scored or row['file_path'] != expected[chunk_id]:
            raise ValueError('ES score inventory differs from the supplied chunks')
        scored[chunk_id] = {'file_path': row['file_path'], 'chunk_id': chunk_id,
                            'cosine_similarity': float(hit['_score']) - 1.0}
    if set(scored) != set(expected):
        raise ValueError('Elasticsearch did not score the complete chunk inventory')
    return [scored[chunk['chunk_id']] for chunk in chunks]
