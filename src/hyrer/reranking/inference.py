"""Single-model Max/Joint inference and score replay with stable tie ordering."""
import math
import time

from hyrer.pipeline import is_single_a, validate_c
from hyrer.retrieval.embeddings import digest
from .evidence import file_packets, rerank_document_text
from .fusion import file_max


def score_texts(rr, query, texts):
    """Use the frozen stable character-length batching, then restore input order."""
    indices = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    rows = rr.score(query, [texts[i] for i in indices])
    scores = [None] * len(texts)
    for i, row in zip(indices, rows, strict=True):
        scores[i] = row['score']
    return scores


def fuse_scores(order, z, u, prior, head=10, joint_weight=.25, prior_weight=4.):
    if (type(head) is not int or not 1 <= head <= 50 or not 0 <= joint_weight <= 1
            or not math.isfinite(prior_weight) or prior_weight < 0):
        raise ValueError('Invalid fusion settings')
    first = order[:head]
    if (set(first) != u.keys() or set(order) != z.keys() or z.keys() != prior.keys()
            or len(order) != len(z) or not all(math.isfinite(v) for scores in (z,u,prior)
                                              for v in scores.values())):
        raise ValueError('Incomplete or nonfinite Max/Joint scores')
    return sorted(first, key=lambda p: -((1-joint_weight)*z[p]+joint_weight*u[p]+prior_weight*prior[p])) + order[head:]


def _source_identity(inp):
    if not is_single_a(inp):
        return {}
    # Span IDs deliberately survive prefix changes, so bind saved scores to the texts too.
    evidence = [(d['file_path'], d['chunk_id'], d['index_text'], d['rerank_text']) for d in inp['documents']]
    return dict(retrieval_backend=inp['retrieval_backend'],
                input_sha256=digest([inp['query'], inp['paths'], inp['prior'], evidence]))


def predict(rr, inp, config, fusion, *, timings=None):
    validate_c(inp)
    identity = _source_identity(inp)
    if inp['status'] == 'failed':
        return dict(**identity, status='failed', chunks=[], order=[], z={}, u={}, ranking=[], fusion=fusion)
    if not inp['paths']:
        return dict(**identity, status='ok', empty_reason=inp.get('empty_reason', 'no_candidates'),
                    chunks=[], order=[], z={}, u={}, ranking=[], fusion=fusion, scoring_seconds=0.0)
    started = time.perf_counter()
    original = dict(rr.config)
    try:
        rr.config.update(batch_size=config['batch_size'], max_tokens=config['max_tokens'])
        chunks = score_texts(rr, inp['query'], [rerank_document_text(d) for d in inp['documents']])
        order,z = file_max(inp['paths'], inp['documents'], chunks)
        max_done = time.perf_counter()
        documents = {p['file_path']:p['document'] for p in file_packets(inp['documents'])}
        rr.config.update(batch_size=config['joint_batch_size'], max_tokens=config['joint_max_tokens'])
        scores = score_texts(rr, inp['query'], [documents[p] for p in order[:fusion['head']]])
        u = dict(zip(order[:fusion['head']], scores, strict=True))
        joint_done = time.perf_counter()
    finally:
        rr.config.clear()
        rr.config.update(original)
    ranking = fuse_scores(order,z,u,inp['prior'],**fusion)
    finished = time.perf_counter()
    if timings is not None:
        timings.update(max_seconds=max_done-started, joint_seconds=joint_done-max_done,
                       fusion_seconds=finished-joint_done)
    return dict(**identity, status='ok', chunks=chunks, order=order, z=z, u=u,
                ranking=ranking, fusion=fusion, scoring_seconds=finished-started)


def replay(inp, record):
    validate_c(inp)
    if any(record.get(k) != v for k, v in _source_identity(inp).items()):
        raise ValueError('Saved scores differ from the single A backend or input')
    if record['status'] != inp['status']:
        raise ValueError('Input and prediction status differ')
    if not inp['paths']:
        if (record['chunks'], record['order'], record['z'], record['u'], record['ranking']) != ([], [], {}, {}, []):
            raise ValueError('Empty candidate input requires empty scores and ranking')
        return dict(record, replay_verified=True)
    order,z = file_max(inp['paths'], inp['documents'], record['chunks'])
    fusion = record.get('fusion', dict(head=10,joint_weight=.25,prior_weight=4.))
    ranking = fuse_scores(order,z,record['u'],inp['prior'],**fusion)
    if (record['order'],record['z'],record['ranking']) != (order,z,ranking):
        raise ValueError('Saved ranking does not match raw score replay')
    return dict(record, replay_verified=True)
