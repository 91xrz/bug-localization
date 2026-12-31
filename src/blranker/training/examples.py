"""File-Max training on identical examples for hard labels and signed 4B margins."""
import math

import torch
from torch.nn import functional as F

from blranker.reranking.evidence import rerank_document_text
from blranker.training.batching import batches
from blranker.training.gradients import file_maxima, margin_mse, score_logits


def encode_report(rr, inp, pairs, gold, limit, teacher=None):
    """The label path needs no teacher data, even to choose its examples."""
    labels = set(gold)
    keys = [(p['left'], p['right']) for p in pairs]
    if (not keys or len(set(keys)) != len(keys)
            or any(a not in labels or b in labels for a, b in keys)):
        raise ValueError('Expected distinct positive-negative pairs')
    needed = {path for pair in keys for path in pair}
    paths = [p for p in inp['paths'] if p in needed]
    if inp['status'] != 'ok' or set(paths) != needed or len(paths) != len(needed):
        raise ValueError('Invalid paired file inventory')
    if teacher is not None and (teacher.keys() != needed or not all(map(math.isfinite, teacher.values()))):
        raise ValueError('Incomplete or nonfinite teacher scores')
    index = {p: i for i, p in enumerate(paths)}
    docs = [d for d in inp['documents'] if d['file_path'] in needed]
    groups = [[i for i, d in enumerate(docs) if d['file_path'] == p] for p in paths]
    if any(not 1 <= len(g) <= 3 for g in groups):
        raise ValueError('Missing or excess file evidence')
    prompts = [f"<Instruct>: {rr.config['instruction']}\n<Query>: {inp['query']}\n<Document>: {rerank_document_text(d)}"
               for d in docs]
    tokens = rr.tokenizer(prompts, add_special_tokens=False, padding=False, truncation=False)['input_ids']
    ids = [rr.prefix + t + rr.suffix for t in tokens]
    if any(len(t) > limit for t in ids):
        raise ValueError('Production token budget exceeded')
    if teacher is None:
        targets = [(index[a], index[b]) for a, b in keys]
    else:
        targets = [(index[a], index[b], teacher[a] - teacher[b]) for a, b in keys]
    return dict(ids=ids, pairs=targets, file_chunks=groups, role='label' if teacher is None else 'kd')


def objective(scores, pairs, role):
    if role == 'label':
        pos, neg = zip(*pairs, strict=True)
        return F.softplus(scores[list(neg)] - scores[list(pos)]).mean()
    if role == 'kd':
        return margin_mse(scores, pairs)
    raise ValueError('Invalid training role')


def update_report(rr, group, budget, divisor):
    """Replay identical padded microbatches to backpropagate through the current winning chunks."""
    chunks = list(batches(group['ids'], budget))
    with torch.no_grad():
        values = [None] * len(group['ids'])
        for ix in chunks:
            scores = score_logits(rr, [group['ids'][i] for i in ix])
            for i, score in zip(ix, scores, strict=True):
                values[i] = score
        detached = torch.stack(values)
    leaves = detached.detach().requires_grad_()
    loss = objective(file_maxima(leaves, group['file_chunks']), group['pairs'], group['role'])
    gradient, = torch.autograd.grad(loss / divisor, leaves)
    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite file-Max loss or gradient')
    for ix in chunks:
        if torch.any(gradient[ix]):
            live = score_logits(rr, [group['ids'][i] for i in ix])
            if not torch.allclose(live.detach(), detached[ix], rtol=0, atol=1e-5):
                raise ValueError('Gradient replay differs from selected Max scores')
            live.backward(gradient[ix])
    return float(loss.detach())
