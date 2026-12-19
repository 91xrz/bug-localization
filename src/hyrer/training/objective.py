"""Scale-calibrated supervision for a single file-Max adapter."""
from fractions import Fraction
import math
from statistics import mean

import torch
from torch.nn import functional as F

from hyrer.training.batching import batches
from hyrer.training.gradients import file_maxima, score_logits


def training_scale(margins):
    errors = [base - teacher for base, teacher in margins]
    if not errors or not all(map(math.isfinite, errors)):
        raise ValueError('Missing or nonfinite training margins')
    rms = math.sqrt(mean(x*x for x in errors))
    if rms <= 0:
        raise ValueError('Degenerate training scale')
    return rms


def components(file_scores, pairs, scale, filtered):
    """Keep the label gradient on every pair and normalize by the full pair count."""
    if not (scale > 0 and math.isfinite(scale)) or not pairs:
        raise ValueError('Invalid pair budget or scale')
    pos, neg, target = zip(*pairs, strict=True)
    student = file_scores[list(pos)] - file_scores[list(neg)]
    teacher = student.new_tensor(target)
    label = F.softplus(-student)
    kd = (student / scale - teacher / scale).square()
    if filtered:
        kd = torch.where(teacher > 0, kd, 0.)
    return label.mean(), kd.mean()


def mixed_update(rr, group, budget, divisor, scale, eta, filtered):
    """Use the original Max gradient replay, adding the two objectives before differentiation."""
    if group['role'] != 'kd' or divisor <= 0 or not 0 < eta < math.inf:
        raise ValueError('Invalid mixing settings')
    bucket = list(batches(group['ids'], budget))
    with torch.no_grad():
        values = [None] * len(group['ids'])
        for ix in bucket:
            result = score_logits(rr, [group['ids'][i] for i in ix])
            for i, value in zip(ix, result, strict=True):
                values[i] = value
        detached = torch.stack(values)
    leaves = detached.detach().requires_grad_()
    z = file_maxima(leaves, group['file_chunks'])
    label, kd = components(z, group['pairs'], scale, filtered)
    loss = label + eta * kd
    gradient, = torch.autograd.grad(loss / divisor, leaves)
    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite mixed objective or gradient')
    for ix in bucket:
        if torch.any(gradient[ix]):
            live = score_logits(rr, [group['ids'][i] for i in ix])
            if not torch.allclose(live.detach(), detached[ix], rtol=0, atol=1e-5):
                raise ValueError('Changed scores during gradient replay')
            live.backward(gradient[ix])
    return float(loss.detach()), float(label.detach()), float(kd.detach())


def best_setting(settings, seeds):
    """Rank a balanced grid of settings, avoiding floating point tie-breaking."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Paired distinct seeds required')
    for row in settings:
        if [item['seed'] for item in row['per_seed']] != list(seeds):
            raise ValueError('Missing or inconsistent seed')
    def key(row):
        return (sum(Fraction(item['ap_sum']) for item in row['per_seed']),
                sum(item['top1_hits'] for item in row['per_seed']),
                -row['epoch'], -row['lr'], -row['eta'])
    return max(settings, key=key)
