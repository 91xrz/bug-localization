"""Single-route candidate selection and input validation."""
from blranker.retrieval import EXACT_BACKEND, require_exact_backend
from blranker.retrieval.aggregation import aggregate_chunk_scores
from blranker.retrieval.candidates import test_role


def is_single_a(value):
    return value.get('mode') == 'single_route' or value.get('candidate_policy') == 'single_A'


def retrieval(scores):
    chunks = (dict(file_path=path, chunk_id=chunk_id, cosine_similarity=score)
              for path, values in scores.items() for chunk_id, score in values)
    rows = aggregate_chunk_scores(chunks)['max']
    if len(rows) != len(scores):
        raise ValueError('Missing chunks in retrieval inventory')
    return rows


def validate_input(inp):
    paths = inp['paths']
    require_exact_backend(inp.get('retrieval_backend'))
    if (inp.get('status') not in ('ok', 'failed') or not isinstance(paths, list)
            or len(set(paths)) != len(paths) or len(paths) > 50
            or any(test_role(path) for path in paths)
            or inp.get('prior', {}).keys() != set(paths)):
        raise ValueError('Invalid single-route candidates')
    if inp['status'] == 'failed' and (paths or inp.get('documents')):
        raise ValueError('Failed inputs must have no candidates')
    if inp['status'] == 'ok' and not isinstance(inp.get('query'), str):
        raise ValueError('Missing query')
    counts, seen = dict.fromkeys(paths, 0), set()
    for document in inp.get('documents', []):
        if (document.get('file_path') not in counts or document.get('chunk_id') in seen
                or not isinstance(document.get('index_text'), str)):
            raise ValueError('Invalid code evidence')
        rerank_document_text(document)
        counts[document['file_path']] += 1
        seen.add(document['chunk_id'])
    if not all(1 <= count <= 3 for count in counts.values()):
        raise ValueError('Expected one to three chunks per candidate file')


def prepare_single_a(source, top_k=50, chunks_per_file=3):
    if not 1 <= top_k <= 50 or not 1 <= chunks_per_file <= 3:
        raise ValueError('Invalid candidate limits')
    status = source.get('status')
    if status not in ('ok', 'failed'):
        raise ValueError('Unknown retrieval status')
    common = {'status': status, 'mode': 'single_route', 'candidate_policy': 'single_A',
              'retrieval_backend': EXACT_BACKEND}
    if status == 'failed':
        result = {**common, 'A': [], 'paths': [], 'prior': {}, 'query': '', 'documents': []}
        validate_input(result)
        return result
    eligible = {path: values for path, values in source.get('scores', {}).items() if not test_role(path)}
    if not eligible:
        result = {**common, 'A': [], 'paths': [], 'prior': {}, 'query': source.get('query', ''),
                  'documents': [], 'empty_reason': 'no_eligible_non_test_files'}
        validate_input(result)
        return result
    selected = retrieval(eligible)[:top_k]
    paths = [row['file_path'] for row in selected]
    low = selected[-1]['score']
    high = selected[0]['score']
    gap = high - low
    prior = {row['file_path']: min(1.0, max(0.0, (row['score'] - low) / gap)) if gap else 0.0
             for row in selected}
    available = {document['chunk_id']: document for document in source['documents']}
    if len(available) != len(source['documents']):
        raise ValueError('Duplicate chunk identity')
    documents = []
    for row in selected:
        for chunk_id in row['top_chunk_ids'][:chunks_per_file]:
            document = available.get(chunk_id)
            if document is None or document['file_path'] != row['file_path']:
                raise ValueError('Missing candidate evidence')
            documents.append(document)
    result = {**common, 'A': paths, 'paths': paths, 'prior': prior,
              'query': source['query'], 'documents': documents}
    validate_input(result)
    return result
