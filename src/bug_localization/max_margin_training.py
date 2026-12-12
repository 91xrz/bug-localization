"""Exact file-Max Margin-MSE with bounded-memory gradient replay."""
import hashlib
import json
import math
from pathlib import Path

import torch

from .head_distillation import batches


def encode_group(reranker, row, limit=1536):
    """Use the production scorer's complete-string tokenization, without cropping."""
    path = Path(row['input_file'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['input_sha256']:
        raise ValueError('Changed input: ' + row['id'])
    inp = json.loads(raw)
    needed = {p[k] for p in row['pairs'] for k in ('left', 'right')}
    paths = [p for p in row['paths'] if p in needed]
    if not paths or needed != set(paths) or row['status'] != 'ok':
        raise ValueError('Invalid training candidate set')
    index = {p: i for i, p in enumerate(paths)}
    docs = [d for d in inp['documents'] if d['file_path'] in needed]
    if set(d['file_path'] for d in docs) != needed:
        raise ValueError('Missing training file chunks')
    texts = [f"<Instruct>: {reranker.config['instruction']}\n<Query>: {inp['query']}\n<Document>: {d['embedding_text']}"
             for d in docs]
    tokenized = reranker.tokenizer(texts, add_special_tokens=False, padding=False,
                                  truncation=False)['input_ids']
    ids = [reranker.prefix + t + reranker.suffix for t in tokenized]
    if any(len(t) > limit for t in ids):
        raise ValueError('Training input exceeds frozen production token limit')
    pairs = []
    for pair in row['pairs']:
        a, b = pair['left'], pair['right']
        expected = row['teacher_scores'][a] - row['teacher_scores'][b]
        if not math.isfinite(pair['target']) or abs(pair['target'] - expected) > 1e-9 or a == b:
            raise ValueError('Invalid raw teacher margin')
        pairs.append((index[a], index[b], pair['target']))
    return {'id': row['id'], 'row': row, 'paths': paths, 'ids': ids, 'pairs': pairs,
            'file_chunks': [[i for i, d in enumerate(docs) if d['file_path'] == p] for p in paths]}


def score_logits(reranker, ids):
    inputs = reranker.tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt')
    inputs = {k: v.to(reranker.model.device) for k, v in inputs.items()}
    values = reranker.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return values[:, reranker.yes_id[0]] - values[:, reranker.no_id[0]]


def file_maxima(scores, groups):
    # torch.max(dim=0) consistently assigns a tie to its first chunk.
    return torch.stack([scores[ix].max(dim=0).values for ix in groups])


def margin_mse(file_scores, pairs):
    if not pairs:
        raise ValueError('Every training report needs teacher pairs')
    left, right, targets = zip(*pairs)
    delta = file_scores[list(left)] - file_scores[list(right)]
    return (delta - file_scores.new_tensor(targets)).square().mean()


def replay_update(reranker, group, budget, divisor=1):
    """Exact current-student Max gradient; replay whole identical padded batches."""
    if divisor < 1:
        raise ValueError('Invalid report accumulation divisor')
    chunks = list(batches(group['ids'], budget))
    with torch.no_grad():
        values = [None] * len(group['ids'])
        for ix in chunks:
            scores = score_logits(reranker, [group['ids'][i] for i in ix])
            for i, score in zip(ix, scores, strict=True):
                values[i] = score
        detached = torch.stack(values)
    leaves = detached.detach().requires_grad_()
    files = file_maxima(leaves, group['file_chunks'])
    loss = margin_mse(files, group['pairs'])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite Margin-MSE')
    gradient, = torch.autograd.grad(loss / divisor, leaves)
    if not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite score gradient')
    for ix in chunks:
        if not torch.any(gradient[ix]):
            continue
        live = score_logits(reranker, [group['ids'][i] for i in ix])
        if not torch.allclose(live.detach(), detached[ix], rtol=0, atol=1e-5):
            raise ValueError('Gradient replay differs from the selected Max scores')
        live.backward(gradient[ix])
    return float(loss.detach())


@torch.no_grad()
def predict_files(reranker, group, budget):
    values = [None] * len(group['ids'])
    for ix in batches(group['ids'], budget):
        scores = score_logits(reranker, [group['ids'][i] for i in ix])
        for i, score in zip(ix, scores, strict=True):
            values[i] = score
    return file_maxima(torch.stack(values), group['file_chunks']).float().cpu().tolist()
