"""Experimental bounded C fusion on a fixed Max-C head.

The caller supplies *only* the files being reranked (normally Max-C Top10)
and is responsible for retaining the original tail and stable tie order.
The AB prior is frozen to p=.5*N(A)+.5*N(B)+.5*E, hence p is in [0, 1.5].
No labels, learned calibration, or candidate selection enter these functions.
"""

import math

import numpy as np


METHODS = ("raw", "common_affine", "minmax", "centered_clip", "centered_tanh")


def stable_order(z, u, p, method, parameter=None, drop=None):
    """Sort using equivalent unnormalized terms to preserve exact native ties.

    Normalizing and then summing float64 contributions can split equal scores
    through roundoff. Keep the bounded components for interpretation, but use
    the algebraically equivalent residual score for the ranking operation.
    ``drop`` optionally removes one signal (0=z, 1=u, 2=p) for ablations.
    """
    components = score_components(z, u, p, method, parameter)
    if drop is not None and drop not in (0, 1, 2):
        raise ValueError("drop must identify z, u, or p")
    if not len(components):
        return np.empty(0, dtype=int)
    if method in ("raw", "common_affine"):
        terms = score_components(z, u, p, "raw")
    elif method in ("centered_clip", "centered_tanh"):
        z, u, p = [np.asarray(values, dtype=np.longdouble) for values in (z, u, p)]
        threshold = np.longdouble(parameter)
        centered = np.column_stack((z - np.median(z), u - np.median(u)))
        residual = (np.clip(centered, -threshold, threshold) if method == "centered_clip"
                    else threshold * np.tanh(centered / threshold))
        terms = np.column_stack((.75 * residual[:, 0], .25 * residual[:, 1], 4 * p))
    else:
        terms = components
    if drop is not None:
        terms[:, drop] = 0.
    return np.argsort(-terms.sum(axis=1), kind="stable")


def _parameter(method, value):
    if method not in METHODS:
        raise ValueError(f"Unknown bounded-C method: {method}")
    if method in ("raw", "common_affine"):
        if value is not None:
            raise ValueError(f"{method} does not accept a parameter")
        return None
    try:
        parameter = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{method} requires a finite numeric parameter") from exc
    if not math.isfinite(parameter):
        raise ValueError("The fusion parameter must be finite")
    if method == "minmax":
        if not 0 <= parameter <= 1:
            raise ValueError("minmax eta must be in [0, 1]")
    elif parameter <= 0:
        raise ValueError("The centered clip/tanh threshold T must be positive")
    return parameter


def _minmax(values):
    shifted = values - values.min()
    span = shifted.max()
    return shifted / span if span else np.zeros_like(values)


def score_components(z, u, p, method, parameter=None):
    """Return an (n, 3) array of weighted z/u/prior contributions.

    ``raw`` is (.75*z, .25*u, 4*p). ``common_affine`` subtracts each
    contribution's minimum and divides all three by the sum of their ranges;
    it preserves raw ordering mathematically, but does NOT fix signal balance.

    ``minmax`` separately maps head z/u to [0,1], with constants mapped to 0.
    Its parameter is eta, with weights (.75*(1-eta), .25*(1-eta), eta).

    The two centered methods subtract each signal's head median and transform
    the residual via clip(x/T, -1, 1) or tanh(x/T), then map to [0,1]. Their
    parameter is T>0 and weights are (1.5*T, .5*T, 6)/(2*T+6). The clip method
    preserves raw pairwise score differences up to a common factor whenever
    neither signal is clipped. Tanh preserves the local slope at the median.

    Every bounded method has nonnegative contributions and a total in [0,1],
    up to floating-point roundoff. Bounds limit maximum possible influence;
    they cannot make a constant signal discriminate or guarantee a rank change.
    Extended-precision intermediates avoid overflow for finite float64 logits.
    """
    parameter = _parameter(method, parameter)
    arrays = [np.asarray(values, dtype=float) for values in (z, u, p)]
    if any(values.ndim != 1 for values in arrays):
        raise ValueError("z, u, and p must be one-dimensional")
    if len({len(values) for values in arrays}) != 1:
        raise ValueError("z, u, and p must have matching lengths")
    if any(not np.isfinite(values).all() for values in arrays):
        raise ValueError("z, u, and p must contain only finite values")
    if np.any(arrays[2] < 0) or np.any(arrays[2] > 1.5):
        raise ValueError("The frozen AB prior p must be in [0, 1.5]")
    if not len(arrays[0]):
        return np.empty((0, 3), dtype=float)

    if method == "raw":
        return np.column_stack((.75 * arrays[0], .25 * arrays[1], 4 * arrays[2]))

    z_ext, u_ext, p_ext = [values.astype(np.longdouble) for values in arrays]
    if method == "common_affine":
        components = np.column_stack((.75 * z_ext, .25 * u_ext, 4 * p_ext))
        shifted = components - components.min(axis=0)
        denominator = shifted.max(axis=0).sum()
        result = shifted / denominator if denominator else np.zeros_like(shifted)
    elif method == "minmax":
        eta = np.longdouble(parameter)
        result = np.column_stack((.75 * (1 - eta) * _minmax(z_ext),
                                  .25 * (1 - eta) * _minmax(u_ext),
                                  eta * p_ext / 1.5))
    else:
        threshold = np.longdouble(parameter)
        centered = np.column_stack((z_ext - np.median(z_ext),
                                    u_ext - np.median(u_ext))) / threshold
        transformed = (np.clip(centered, -1, 1) if method == "centered_clip"
                       else np.tanh(centered))
        model_weight = threshold / (threshold + 3)
        prior_weight = 3 / (threshold + 3)
        bounded = (transformed + 1) / 2
        result = np.column_stack((.75 * model_weight * bounded[:, 0],
                                  .25 * model_weight * bounded[:, 1],
                                  prior_weight * p_ext / 1.5))
    return np.asarray(result, dtype=float)
