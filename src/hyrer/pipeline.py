"""Label-free HyRER assembly from raw AST64 similarities and pre-fix evidence."""
from fractions import Fraction
import math

from hyrer.retrieval.aggregation import aggregate_chunk_scores
from hyrer.retrieval.candidates import rank_current_b
from hyrer.retrieval.candidates import test_role


def best_seed(selected):
    """Within the locked E5 setting compare exact development AP, Top1, then smaller seed."""
    records = selected['per_seed']
    if not records or len(set(r['seed'] for r in records)) != len(records):
        raise ValueError('Missing or duplicate development seeds')
    return max(records, key=lambda r: (Fraction(r['ap_sum']), r['top1_hits'], -r['seed']))


def retrieval(scores, column):
    """Reconstruct the complete A or Q0 ranking. ES adds one to raw cosine scores."""
    chunks = (dict(file_path=path, chunk_id=cid, cosine_similarity=values[column])
              for path, chunks in scores.items() for cid, *values in chunks)
    rows = aggregate_chunk_scores(chunks)['max']
    if len(rows) != len(scores):
        raise ValueError('Missing chunks in the pre-fix inventory')
    return [dict(file_path=r['file_path'], rank=r['rank'], score=1+r['score'],
                 top_chunk_ids=r['top_chunk_ids']) for r in rows]


def validate_c(inp):
    paths = inp['paths']
    if (inp['status'] not in ('ok', 'failed') or not isinstance(paths, list)
            or len(set(paths)) != len(paths) or len(paths) > 50
            or (inp.get('candidate_policy') != 'A' and any(test_role(p) for p in paths))
            or inp['prior'].keys() != set(paths)
            or any(not math.isfinite(v) or not 0 <= v <= 1.5 for v in inp['prior'].values())):
        raise ValueError('Invalid UnionPlainClip candidates or priors')
    if inp['status'] == 'failed' and (paths or inp['documents'] or inp.get('B')):
        raise ValueError('Upstream failures require an empty ranking')
    if inp['status'] == 'ok' and not inp['query'].strip():
        raise ValueError('Missing C query')
    counts, seen = dict.fromkeys(paths, 0), set()
    for d in inp['documents']:
        if (d['file_path'] not in counts or d['chunk_id'] in seen or not d['embedding_text'].strip()):
            raise ValueError('Invalid or duplicate code evidence')
        counts[d['file_path']] += 1
        seen.add(d['chunk_id'])
    if not all(1 <= n <= 3 for n in counts.values()):
        raise ValueError('Expected one to three chunks per file')


def prepare_abc(source):
    """Input scores are {path: [[chunk_id, cosine_A, cosine_Q0], ...]} for every file."""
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
