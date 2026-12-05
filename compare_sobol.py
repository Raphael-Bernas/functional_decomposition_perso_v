"""Finite Sobol decomposition of the donor-averaged coalition game.

For a fixed recipient row x, values[s] is the vector output averaged over the
anchor donors when the groups in bit mask s come from x. Sobol independence
here is an experimental choice about fair Boolean inclusion bits. Donors
retain their original joint distribution within every hybrid evaluation.
"""

from operator import index

import numpy as np


def _cube(array):
    values = np.asarray(array, dtype=np.float64)
    if values.ndim == 0 or not values.size or len(values) & (len(values) - 1):
        raise ValueError("Expected a complete nonempty cube of 2**d finite values")
    if not np.isfinite(values).all():
        raise ValueError("Every coalition value must be finite")
    return values


def _transform(values, inverse=False):
    """Walsh transform with character 2b−1, using O(d * 2**d) operations per output."""
    out = values.copy(order="C")
    n = len(out)
    step = 1
    while step < n:
        block = out.reshape(n // (2 * step), 2, step, -1)
        low, high = block[:, 0], block[:, 1]
        left = low.copy()
        if inverse:
            np.subtract(left, high, out=low)
            np.add(left, high, out=high)
        else:
            np.add(left, high, out=low)
            np.subtract(high, left, out=high)
        step *= 2
    if not inverse:
        out /= n
    return out


def sobol_coefficients(values):
    """Return exact signed components at the full coalition, in integer-mask order.

    Input shape is (2**d, ...) with one scalar or vector per coalition. The
    empty component is the uniform game mean. All terms sum to values[-1].
    """
    return _transform(_cube(values))


def sobol_predict(coefficients, masks, order):
    """Evaluate the uniform-L2 optimal degree-at-most-order reconstruction."""
    coefficients = _cube(coefficients)
    masks = np.asarray(masks)
    if masks.ndim != 1 or (masks.size and masks.dtype.kind not in "iu"):
        raise ValueError("masks must be a one-dimensional sequence of integer masks")
    if np.any(masks < 0) or np.any(masks >= len(coefficients)):
        raise ValueError("Coalition mask out of range")
    if index(order) < 0:
        raise ValueError("order must be nonnegative")
    kept = np.fromiter((m.bit_count() <= order for m in range(len(coefficients))),
                       dtype=bool, count=len(coefficients))
    if len(masks) == 1 and masks[0] == len(coefficients) - 1:
        return coefficients[kept].sum(axis=0, keepdims=True)
    truncated = np.zeros_like(coefficients)
    truncated[kept] = coefficients[kept]
    return _transform(truncated, inverse=True)[masks.astype(np.intp)]


def sobol_indices(coefficients):
    """Normalize pure Sobol effects by the sum of variances across output coordinates.

    'subset' is indexed by bit mask, 'first' and 'total' by group index, and
    'order' by cardinality starting at zero. Constant games have undefined
    normalized indices (NaN). A scalar token-specific analysis can be obtained
    by passing only its coefficient column.
    """
    coefficients = _cube(coefficients)
    n = len(coefficients)
    d = n.bit_length() - 1
    energy = np.square(coefficients.reshape(n, -1)).sum(axis=1)
    energy[0] = 0.0
    variance = float(energy.sum())
    subset = energy / variance if variance else np.full(n, np.nan)
    masks = np.arange(n)
    cardinality = np.fromiter((m.bit_count() for m in range(n)), dtype=int, count=n)
    first = subset[1 << np.arange(d)]
    total = np.array([subset[(masks & (1 << feature)) != 0].sum() for feature in range(d)])
    order = np.bincount(cardinality, weights=subset, minlength=d + 1)
    return dict(variance=variance, subset=subset, first=first, total=total, order=order)
