"""Label-free HyRER assembly from raw AST64 similarities and pre-fix evidence."""
import math

from hyrer.reranking.evidence import rerank_document_text
from hyrer.retrieval import EXACT_BACKEND, require_exact_backend
from hyrer.retrieval.aggregation import aggregate_chunk_scores
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.chunking import format_chunk_text, format_prefix, span_id


def retrieval(scores, column, *, offset=1.0):
    """Only the legacy A/Q0 rankings use the ES score offset."""
    chunks = (dict(file_path=path, chunk_id=cid, cosine_similarity=values[column])
              for path, chunks in scores.items() for cid, *values in chunks)
    rows = aggregate_chunk_scores(chunks)['max']
    if len(rows) != len(scores):
        raise ValueError('Missing chunks in the pre-fix inventory')
    return [dict(file_path=r['file_path'], rank=r['rank'], score=offset+r['score'],
                 top_chunk_ids=r['top_chunk_ids']) for r in rows]


def is_single_a(inp):
    return inp.get('mode') == 'single_route' or inp.get('candidate_policy') == 'single_A'


def validate_c(inp):
    paths = inp['paths']
    single = is_single_a(inp)
    if single:
        require_exact_backend(inp.get('retrieval_backend'))
    upper = 1.0 if single else 1.5
    if (inp['status'] not in ('ok', 'failed') or not isinstance(paths, list)
            or len(set(paths)) != len(paths) or len(paths) > 50
            or ((single or inp.get('candidate_policy') != 'A') and any(test_role(p) for p in paths))
            or (single and inp.get('B'))
            or inp['prior'].keys() != set(paths)
            or any(not math.isfinite(v) or not 0 <= v <= upper for v in inp['prior'].values())):
        raise ValueError('Invalid candidates or priors')
    if inp['status'] == 'failed' and (paths or inp['documents'] or inp.get('B')):
        raise ValueError('Upstream failures require an empty ranking')
    if inp['status'] == 'ok' and not inp['query'].strip():
        raise ValueError('Missing C query')
    counts, seen = dict.fromkeys(paths, 0), set()
    for d in inp['documents']:
        index_text = d.get('index_text') if single else d.get('index_text', d.get('embedding_text'))
        if (d['file_path'] not in counts or d['chunk_id'] in seen
                or not isinstance(index_text, str) or not index_text.strip()):
            raise ValueError('Invalid or duplicate code evidence')
        text = rerank_document_text(d)
        if single and 'structure' in d:
            # Full records from a saved source can be checked against the original span.
            try:
                fields = d['structure']['clipped_fields']
                expected_id = span_id(d['route'], d['file_path'], d['parent_id'], d['start_byte'], d['end_byte'])
                expected_index = format_chunk_text(format_prefix(fields, d['prefix_mode']), d['code'])
                expected_rerank = format_chunk_text(format_prefix(fields, 'S3'), d['code'])
            except (KeyError, TypeError) as exc:
                raise ValueError('Incomplete single A chunk metadata') from exc
            if (d['chunk_id'], index_text, text) != (expected_id, expected_index, expected_rerank):
                raise ValueError('Single A chunk ID, index text or S3 reranking evidence changed')
        counts[d['file_path']] += 1
        seen.add(d['chunk_id'])
    if not all(1 <= n <= 3 for n in counts.values()):
        raise ValueError('Expected one to three chunks per file')


def prepare_single_a(source, *, top_k=50, chunks_per_file=3):
    """Assemble single-route non-test Top-K candidates, [0, 1] priors and top chunks without B."""
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise ValueError('top_k must be an integer in [1, 50]')
    if type(chunks_per_file) is not int or not 1 <= chunks_per_file <= 3:
        raise ValueError('chunks_per_file must be an integer in [1, 3]')
    status = source['status']
    if status not in ('ok', 'failed'):
        raise ValueError('Unknown upstream status')
    if status == 'ok' or 'retrieval_backend' in source:
        require_exact_backend(source.get('retrieval_backend'))
    common = dict(status=status, mode='single_route', candidate_policy='single_A',
                  retrieval_backend=EXACT_BACKEND)
    if status == 'failed':
        if source.get('documents') or source.get('hypothesis'):
            raise ValueError('Expected an empty failed single-route source')
        prepared = dict(**common, A=[], paths=[], prior={}, query='', documents=[])
        validate_c(prepared)
        return prepared
    for chunks in source['scores'].values():
        if not chunks or any(len(row) != 2 for row in chunks):
            raise ValueError('Missing or malformed single-route chunk scores')
    eligible_scores = {path: chunks for path, chunks in source['scores'].items() if not test_role(path)}
    if not eligible_scores:
        prepared = dict(**common, A=[],
                        empty_reason=source.get('empty_reason') or 'no_eligible_non_test_files',
                        query=source['query'], paths=[], prior={}, documents=[])
        validate_c(prepared)
        return prepared
    selected = retrieval(eligible_scores, 0, offset=0.0)[:top_k]
    paths = [r['file_path'] for r in selected]
    s1, sk = selected[0]['score'], selected[-1]['score']
    gap = s1 - sk
    prior = {r['file_path']: (min(1.0, max(0.0, (r['score'] - sk) / gap)) if gap > 0 else 0.0)
             for r in selected}
    available = {d['chunk_id']: d for d in source['documents']}
    if len(available) != len(source['documents']):
        raise ValueError('Duplicate document ID')
    docs = []
    for row in selected:
        path = row['file_path']
        for cid in row['top_chunk_ids'][:chunks_per_file]:
            if cid not in available or available[cid]['file_path'] != path:
                raise ValueError(f'Missing or unpaired single-route evidence for {path}')
            docs.append(available[cid])
    prepared = dict(**common, A=paths,
                    query=source['query'], paths=paths, prior=prior, documents=docs)
    validate_c(prepared)
    return prepared


def prepare_abc(source):
    """Input scores are {path: [[chunk_id, cosine_A, cosine_Q0], ...]} for every file."""
    from hyrer.retrieval.candidates import rank_current_b
    status = source['status']
    if status not in ('ok', 'failed'):
        raise ValueError('Unknown upstream status')
    failed = status == 'failed'
    for chunks in source['scores'].values():
        if any(len(row) != (2 if failed else 3) for row in chunks):
            raise ValueError('Missing or unexpected retrieval view')
    a = retrieval(source['scores'], 0)
    result = dict(A=[r['file_path'] for r in a[:50]], status=status)
    if failed:
        if source.get('documents') or source.get('hypothesis'):
            raise ValueError('Expected a failed hypothesis')
        return dict(**result, B=[], paths=[], prior={}, query='', documents=[])
    b = retrieval(source['scores'], 1)
    policy = rank_current_b(a, b, source['report'], source['symbols'])
    first, other = ({r['file_path']: r['top_chunk_ids'] for r in rows} for rows in (a, b))
    available = {d['chunk_id']: d for d in source['documents']}
    if len(available) != len(source['documents']):
        raise ValueError('Duplicate document ID')
    docs = []
    for path in policy['AB']:
        ids = list(dict.fromkeys(first[path][:1] + other[path]))[:3]
        for cid in ids:
            if cid not in available or available[cid]['file_path'] != path:
                raise ValueError(f'Missing or unpaired A/Q0 evidence for {path}')
            docs.append(available[cid])
    prepared = dict(**result, query=source['query'], B=policy['B'], paths=policy['AB'],
                    prior=policy['prior'], documents=docs)
    validate_c(prepared)
    return prepared
