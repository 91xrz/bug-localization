"""Matched supervision for teachers with strict orders or exact score ties."""
import math

import torch
from torch.nn import functional as F

from .head_distillation import objective


def descending_midranks(values):
    """Return zero-based average ranks, with no preference within an exact tie."""
    if not values or not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("Expected finite numeric teacher scores")
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    result = [None] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            result[i] = (start + end - 1) / 2
        start = end
    return result


def guarded_pairs(labels, ranks):
    if len(labels) != len(ranks):
        raise ValueError("Unpaired teacher ranks")
    return [(i, j, (.2 if labels[i] == labels[j] else 1.) / math.log2(ri + 2))
            for i, ri in enumerate(ranks) for j, rj in enumerate(ranks)
            if ri < rj and (labels[i] or not labels[j])]


def pilot_objective(scores, labels, ranks, teacher_weight=.5, protection_weight=.25):
    # All three arms share the same AP, first-hit and baseline-first protection terms.
    loss = objective(scores, labels, None, 'distill_guarded', teacher_weight, protection_weight)
    pairs = guarded_pairs(labels, ranks) if ranks is not None else []
    if pairs:
        i, j, w = zip(*pairs)
        weights = scores.new_tensor(w)
        margins = scores[list(j)] - scores[list(i)]
        loss = loss + teacher_weight * torch.dot(weights, F.softplus(margins)) / weights.sum()
    return loss
