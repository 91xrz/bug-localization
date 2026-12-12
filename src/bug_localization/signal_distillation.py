"""Matched loss ablations for frozen, training-only hard candidate pairs."""
import math

import torch
from torch.nn import functional as F

from .head_distillation import objective as original_objective

ARMS = ('gold_control', 'rank_teacher', 'focus_gold', 'focus_teacher')


def mine_focus(labels, scores, max_negatives=3, near_margin=1.0):
    """Only original base scores and training gold select the shared hard pairs."""
    if len(labels) != len(scores) or not all(math.isfinite(v) for v in scores):
        raise ValueError('Invalid mining scores')
    positive = [i for i, y in enumerate(labels) if y]
    negative = sorted((i for i, y in enumerate(labels) if not y), key=lambda i: (-scores[i], i))
    if not positive or not negative:
        return {'pairs': [], 'report_weight': 0.0, 'base_top1_wrong': False}
    best_positive = max(scores[i] for i in positive)
    hard = [i for i in negative if scores[i] >= best_positive - near_margin][:max_negatives]
    first = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return {'pairs': [[p, n] for p in positive for n in hard],
            'report_weight': 2.0 if not labels[first] else 1.0,
            'base_top1_wrong': not bool(labels[first])}


def focus_term(scores, labels, teacher_ranks, mining, teacher=False):
    pairs = mining['pairs']
    if any(p == n or not labels[p] or labels[n] for p, n in pairs):
        raise ValueError('Focus pairs must be gold positive versus negative')
    if teacher and teacher_ranks is not None and sorted(teacher_ranks) != list(range(len(labels))):
        raise ValueError('Teacher ranks must be an exact permutation')
    if teacher and teacher_ranks is None:
        return scores.sum() * 0.0
    values, weights = [], []
    for positive, negative in pairs:
        if teacher:
            rp, rn = teacher_ranks[positive], teacher_ranks[negative]
            if rp > rn:
                continue
            # Rank discounts are ordinal loss weights, not teacher probabilities.
            weight = 1.0 / (math.log2(rp + 2) * math.log2(rn + 2))
        else:
            weight = 1.0
        values.append(F.softplus(scores[negative] - scores[positive]))
        weights.append(weight)
    if not values:
        return scores.sum() * 0.0
    w = scores.new_tensor(weights)
    return mining['report_weight'] * (torch.stack(values) * w).sum() / w.sum()


def loss_terms(scores, labels, teacher_ranks, mining, arm, teacher_weight=.5, protection_weight=.25):
    if arm not in ARMS:
        raise ValueError('Unknown signal arm')
    gold = original_objective(scores, labels, None, 'supervised')
    y = torch.as_tensor(labels, dtype=torch.bool, device=scores.device)
    protection = protection_weight * F.softplus(scores[~y] - scores[0]).mean() if labels[0] else scores.sum() * 0.0
    if arm == 'rank_teacher':
        # Exact original protected rank objective; protection is shared by all arms.
        extra = original_objective(scores, labels, teacher_ranks, 'distill_guarded',
                                   teacher_weight, 0.0) - gold
    elif arm in ('focus_gold', 'focus_teacher'):
        extra = teacher_weight * focus_term(scores, labels, teacher_ranks, mining, arm == 'focus_teacher')
    else:
        extra = scores.sum() * 0.0
    return {'gold': gold, 'protection': protection, 'auxiliary': extra}


def screening_gate(fixed, cfg):
    """No best-seed selection: require matched improvements in both registered seeds."""
    comparisons = {}
    for control in cfg['gate_controls']:
        deltas = [{k: focus[k] - baseline[k] for k in ('Top1', 'MAP@10')}
                  for focus, baseline in zip(fixed['focus_teacher'], fixed[control], strict=True)]
        mean = {k: sum(d[k] for d in deltas) / len(deltas) for k in ('Top1', 'MAP@10')}
        passed = (all(d[k] >= -1e-12 for d in deltas for k in mean)
                  and mean['Top1'] >= cfg['minimum_mean_top1_gain'] - 1e-12
                  and mean['MAP@10'] >= cfg['minimum_mean_map_gain'] - 1e-12)
        comparisons[control] = {'per_seed_deltas': deltas, 'mean_delta': mean, 'passed': passed}
    passed = all(v['passed'] for v in comparisons.values())
    return {'passed': passed, 'comparisons': comparisons,
            'decision': 'candidate_for_fresh_validation' if passed else 'stop_this_recipe',
            'scope': 'Development screening of this fixed recipe; not a significance test or proof about all distillation.'}
