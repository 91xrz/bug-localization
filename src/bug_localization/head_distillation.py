"""Label-separated inputs and report-level objectives for head reranker distillation."""
import math

import torch
from torch.nn import functional as F


def minmax(values):
    lo, hi = min(values), max(values)
    return [(x - lo) / (hi - lo) for x in values] if hi > lo else [0.0] * len(values)


def rank_head(paths, scores, baseline_scores, weight):
    if len(paths) != len(set(paths)) or not len(paths) == len(scores) == len(baseline_scores):
        raise ValueError('Unpaired candidate scores')
    if not 0 <= weight <= 1 or not all(math.isfinite(v) for v in scores + baseline_scores):
        raise ValueError('Invalid score or fusion weight')
    # Paths are in the exact frozen baseline order; ties preserve that order.
    if weight == 0:
        return list(paths)
    base, student = minmax(baseline_scores), minmax(scores)
    order = sorted(range(len(paths)), key=lambda i: (-(1 - weight) * base[i] - weight * student[i], i))
    return [paths[i] for i in order]


def encode_input(tokenizer, prefix, suffix, instruction, query, document, limit):
    """This boundary accepts text only. Explicit head/tail cropping is recorded."""
    if not query.strip() or not document.strip():
        raise ValueError('Empty report or file evidence')
    intro = tokenizer.encode('<Instruct>: ' + instruction + '\n<Query>: ', add_special_tokens=False)
    separator = tokenizer.encode('\n<Document>: ', add_special_tokens=False)
    marker = tokenizer.encode('\n[... omitted to fit student context ...]\n', add_special_tokens=False)
    q, d = [tokenizer.encode(v, add_special_tokens=False) for v in (query, document)]
    available = limit - len(prefix) - len(suffix) - len(intro) - len(separator)
    if available < 256:
        raise ValueError('Context too small')
    # Preserve full code when possible, while reserving space for the report.
    d_budget = min(len(d), max(1536, available - min(len(q), 2048)))
    d_budget = min(d_budget, available - min(len(q), 256))
    q_budget = available - d_budget
    def crop(ids, budget):
        if len(ids) <= budget:
            return ids
        if budget <= len(marker):
            raise ValueError('Invalid cropping budget')
        room = budget - len(marker)
        left = (3 * room) // 4
        return ids[:left] + marker + ids[-(room - left):]
    qs, ds = crop(q, q_budget), crop(d, d_budget)
    ids = prefix + intro + qs + separator + ds + suffix
    if len(ids) > limit:
        raise ValueError('Encoded input overflow')
    return ids, {'input_tokens': len(ids), 'original_query_tokens': len(q), 'original_document_tokens': len(d),
                 'query_truncated': len(q) > q_budget, 'document_truncated': len(d) > d_budget}


def batches(ids, budget):
    """Length buckets are independent of labels and model outcomes."""
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    group = []
    for i in order:
        if group and max(len(ids[i]), max(len(ids[j]) for j in group)) * (len(group) + 1) > budget:
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def ap_swap_weights(scores, labels):
    """Detached absolute AP change when a positive and negative exchange ranks."""
    n = len(labels)
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    pos = [i for i, y in enumerate(labels) if y]
    neg = [i for i, y in enumerate(labels) if not y]
    def ap(ranking):
        hits = 0
        total = 0.0
        for rank, i in enumerate(ranking, 1):
            if labels[i]:
                hits += 1
                total += hits / rank
        return total / len(pos)
    reference = ap(order)
    matrix = []
    for p in pos:
        row = []
        for q in neg:
            copy = order.copy()
            a, b = copy.index(p), copy.index(q)
            copy[a], copy[b] = copy[b], copy[a]
            row.append(max(abs(ap(copy) - reference), 1e-3))
        matrix.append(row)
    return scores.new_tensor(matrix)


def objective(scores, labels, teacher_ranks, arm, teacher_weight=.5, protection_weight=.25):
    """Teacher rank is ordinal supervision, never a calibrated probability."""
    if arm not in ('supervised', 'distill_raw', 'distill_guarded'):
        raise ValueError('Unknown training arm')
    y = torch.as_tensor(labels, device=scores.device, dtype=torch.bool)
    if not y.any() or y.all():
        raise ValueError('Training group needs a labeled positive and a competitor')
    margin = scores[~y][None, :] - scores[y][:, None]
    weights = ap_swap_weights(scores.detach().cpu(), labels).to(scores.device)
    pair = (weights * F.softplus(margin)).sum() / weights.sum()
    top1 = torch.logsumexp(scores, 0) - torch.logsumexp(scores[y], 0)
    loss = .65 * top1 + .35 * pair
    if arm != 'supervised' and teacher_ranks is not None:
        if sorted(teacher_ranks) != list(range(len(labels))):
            raise ValueError('Teacher did not provide an exact permutation')
        terms, weights = [], []
        for i, ri in enumerate(teacher_ranks):
            for j, rj in enumerate(teacher_ranks):
                if ri >= rj:
                    continue
                if arm == 'distill_guarded' and not labels[i] and labels[j]:
                    continue
                w = 1.0 / math.log2(ri + 2)
                if arm == 'distill_guarded' and labels[i] == labels[j]:
                    w *= .2
                terms.append(F.softplus(scores[j] - scores[i]))
                weights.append(w)
        if terms:
            ws = scores.new_tensor(weights)
            loss = loss + teacher_weight * (torch.stack(terms) * ws).sum() / ws.sum()
    if arm == 'distill_guarded' and labels[0]:
        # Only training labels determine this loss. No label is used at inference.
        loss = loss + protection_weight * F.softplus(scores[~y] - scores[0]).mean()
    return loss
