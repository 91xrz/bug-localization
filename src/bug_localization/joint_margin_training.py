"""Signed joint-score Margin-MSE on immutable student Max heads."""
import hashlib
import json
import math
from pathlib import Path

import torch

from .evidence_packets import file_packets
from .head_distillation import batches
from .max_margin_training import margin_mse, score_logits


def packet_inputs(row):
    raw = Path(row['input_file']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['input_sha256']:
        raise ValueError('Frozen joint input changed: ' + row['id'])
    inp = json.loads(raw)
    if row['status'] != 'ok' or inp['status'] != 'ok':
        raise ValueError('Cannot train on an upstream failure')
    for key in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
        if key in row and inp.get(key) != row[key]:
            raise ValueError('Joint report identity differs: ' + key)
    head = row['head']
    if not head or len(head) > 10 or len(head) != len(set(head)) or head != row['max_order'][:10]:
        raise ValueError('Joint training head differs from the frozen Max head')
    canonical = {p['file_path']: p for p in file_packets(inp['documents'])}
    stored = {p['file_path']: p for p in inp['packets']}
    if len(stored) != len(inp['packets']) or set(stored) != set(canonical):
        raise ValueError('Joint packet inventory differs')
    if any(stored[p]['document'] != canonical[p]['document'] for p in canonical):
        raise ValueError('Joint evidence differs from the selected code blocks')
    if not set(head) <= set(canonical):
        raise ValueError('Missing frozen-head joint packet')
    return inp['query'], [canonical[p] for p in head]


def encode_group(reranker, row, limit=4096):
    """Encode all head packets with the exact production whole-string prompt."""
    if limit != 4096:
        raise ValueError('Joint training uses the frozen4096 token limit')
    query, packets = packet_inputs(row)
    paths = list(row['head'])
    texts = [f"<Instruct>: {reranker.config['instruction']}\n<Query>: {query}\n<Document>: {p['document']}"
             for p in packets]
    tokens = reranker.tokenizer(texts, add_special_tokens=False, padding=False,
                                truncation=False)['input_ids']
    ids = [reranker.prefix + token_ids + reranker.suffix for token_ids in tokens]
    if len(ids) != len(paths) or any(not value or len(value) > limit for value in ids):
        raise ValueError('Joint input exceeds the frozen production token limit')
    teacher = row['teacher_joint_scores']
    if set(teacher) != set(paths) or not all(math.isfinite(s) for s in teacher.values()):
        raise ValueError('Incomplete or nonfinite teacher joint scores')
    index = {p: i for i, p in enumerate(paths)}
    pairs, seen = [], set()
    for pair in row['pairs']:
        left, right, target = pair['left'], pair['right'], pair['target']
        if left not in index or right not in index or left == right:
            raise ValueError('Joint pair leaves the frozen Max head')
        key = frozenset((left, right))
        if key in seen:
            raise ValueError('Duplicate unordered joint pair')
        seen.add(key)
        expected = teacher[left] - teacher[right]
        if not math.isfinite(target) or abs(target - expected) > 1e-9:
            raise ValueError('Joint target is not the signed raw teacher margin')
        pairs.append((index[left], index[right], target))
    if not pairs:
        raise ValueError('Every training report requires joint teacher pairs')
    return {'id': row['id'], 'row': row, 'paths': paths, 'ids': ids,
            'pairs': pairs, 'file_chunks': [[i] for i in range(len(paths))]}


def replay_update(reranker, group, budget, divisor=1):
    """Exact gradient of mean pair loss; each packet has one file score."""
    if divisor < 1 or budget < max(map(len, group['ids'])):
        raise ValueError('Invalid report divisor or joint microbatch budget')
    chunks = list(batches(group['ids'], budget))
    with torch.no_grad():
        values = [None] * len(group['ids'])
        for ix in chunks:
            scores = score_logits(reranker, [group['ids'][i] for i in ix])
            for i, score in zip(ix, scores, strict=True):
                values[i] = score
        detached = torch.stack(values)
    leaves = detached.detach().requires_grad_()
    loss = margin_mse(leaves, group['pairs'])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite joint Margin-MSE')
    gradient, = torch.autograd.grad(loss / divisor, leaves)
    if not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite joint score gradient')
    for ix in chunks:
        if not torch.any(gradient[ix]):
            continue
        live = score_logits(reranker, [group['ids'][i] for i in ix])
        if not torch.allclose(live.detach(), detached[ix], rtol=0, atol=1e-5):
            raise ValueError('Joint gradient replay does not reproduce the same scores')
        live.backward(gradient[ix])
    return float(loss.detach())


@torch.no_grad()
def predict_files(reranker, group, budget):
    values = [None] * len(group['ids'])
    for ix in batches(group['ids'], budget):
        scores = score_logits(reranker, [group['ids'][i] for i in ix])
        for i, score in zip(ix, scores.tolist(), strict=True):
            values[i] = score
    return values
