"""Single-route reranking and the registered BLRanker fusion."""
import math
import time

from blranker import BETA, FUSION, PRIOR
from blranker.pipeline import validate_input
from .evidence import file_packets, rerank_document_text
from .fusion import file_max


def score_texts(reranker, query, texts):
    indices = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    rows = reranker.score(query, [texts[index] for index in indices])
    scores = [None] * len(texts)
    for index, row in zip(indices, rows, strict=True):
        scores[index] = row['score']
    return scores


def fuse_scores(order, max_scores, joint_scores, prior, head=10,
                joint_weight=BETA, prior_weight=PRIOR):
    if (type(head) is not int or not 1 <= head <= 50 or not 0 <= joint_weight <= 1
            or not math.isfinite(prior_weight) or prior_weight < 0):
        raise ValueError('Invalid fusion settings')
    first = order[:head]
    if (set(first) != joint_scores.keys() or set(order) != max_scores.keys()
            or max_scores.keys() != prior.keys()
            or not all(math.isfinite(value) for values in (max_scores, joint_scores, prior)
                       for value in values.values())):
        raise ValueError('Incomplete fusion scores')
    return sorted(first, key=lambda path: -((1 - joint_weight) * max_scores[path]
                                             + joint_weight * joint_scores[path]
                                             + prior_weight * prior[path])) + order[head:]


def predict(reranker, inp, reranker_config, fusion=None):
    fusion = FUSION if fusion is None else fusion
    validate_input(inp)
    if inp['status'] == 'failed':
        return {'status': 'failed', 'ranking': [], 'fusion': fusion}
    if not inp['paths']:
        return {'status': 'ok', 'ranking': [], 'fusion': fusion,
                'empty_reason': inp.get('empty_reason', 'no_candidates')}
    if reranker is None:
        return {'status': 'ok', 'ranking': inp['paths'], 'fusion': None, 'base_model': True}
    started = time.perf_counter()
    original = dict(reranker.config)
    try:
        reranker.config.update(batch_size=reranker_config['batch_size'],
                               max_tokens=reranker_config['max_tokens'])
        chunk_scores = score_texts(reranker, inp['query'],
                                   [rerank_document_text(document) for document in inp['documents']])
        order, max_scores = file_max(inp['paths'], inp['documents'], chunk_scores)
        packets = {packet['file_path']: packet['document'] for packet in file_packets(inp['documents'])}
        reranker.config.update(batch_size=reranker_config['joint_batch_size'],
                               max_tokens=reranker_config['joint_max_tokens'])
        joint_values = score_texts(reranker, inp['query'], [packets[path] for path in order[:fusion['head']]])
        joint_scores = dict(zip(order[:fusion['head']], joint_values, strict=True))
    finally:
        reranker.config.clear()
        reranker.config.update(original)
    ranking = fuse_scores(order, max_scores, joint_scores, inp['prior'], **fusion)
    return {'status': 'ok', 'ranking': ranking, 'order': order,
            'max_scores': max_scores, 'joint_scores': joint_scores,
            'fusion': fusion, 'scoring_seconds': time.perf_counter() - started}
