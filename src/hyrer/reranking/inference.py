"""Single-model Max/Joint inference and score replay with stable tie ordering."""
import math
import time

from hyrer.pipeline import validate_c
from .evidence import file_packets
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


def predict(rr, inp, config, fusion):
    validate_c(inp)
    if inp['status'] == 'failed':
        return dict(status='failed', chunks=[], order=[], z={}, u={}, ranking=[], fusion=fusion)
    started = time.monotonic()
    original = dict(rr.config)
    try:
        rr.config.update(batch_size=config['batch_size'], max_tokens=config['max_tokens'])
        chunks = score_texts(rr, inp['query'], [d['embedding_text'] for d in inp['documents']])
        order,z = file_max(inp['paths'], inp['documents'], chunks)
        documents = {p['file_path']:p['document'] for p in file_packets(inp['documents'])}
        rr.config.update(batch_size=config['joint_batch_size'], max_tokens=config['joint_max_tokens'])
        scores = score_texts(rr, inp['query'], [documents[p] for p in order[:fusion['head']]])
        u = dict(zip(order[:fusion['head']], scores, strict=True))
    finally:
        rr.config.clear()
        rr.config.update(original)
    return dict(status='ok', chunks=chunks, order=order, z=z, u=u,
                ranking=fuse_scores(order,z,u,inp['prior'],**fusion), fusion=fusion,
                scoring_seconds=time.monotonic()-started)


def replay(inp, record):
    validate_c(inp)
    if record['status'] != inp['status']:
        raise ValueError('Input and prediction status differ')
    order,z = file_max(inp['paths'], inp['documents'], record['chunks'])
    fusion = record.get('fusion', dict(head=10,joint_weight=.25,prior_weight=4.))
    ranking = fuse_scores(order,z,record['u'],inp['prior'],**fusion)
    if (record['order'],record['z'],record['ranking']) != (order,z,ranking):
        raise ValueError('Saved ranking does not match raw score replay')
    return dict(record, replay_verified=True)
