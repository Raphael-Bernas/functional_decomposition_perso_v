"""Pinned vector-valued estimators used for the deletion-budget comparison."""
from functools import lru_cache
from math import comb
import warnings

import numpy as np

from .kernel import M, geometry, wls, solve
from compare_shap_sampled import _aggregate_ksii, _monte_carlo_sii
from frontier_methods import (
    _decode_cube,
    _degrees,
    _exact_index,
    _product_design,
    product_coefficients,
)

METHODS = ("kernel", "svarm", "faithful", "sobol")
_cached_geometry = lru_cache(maxsize=3)(geometry)


def proposal(d):
    return np.array([M if t in (0, d) else 1 / (t * (d - t)) for t in range(d + 1)])


def kernel_draw(d, n, seed, paired=False):
    from shapiq.approximator.sampling import CoalitionSampler

    q = proposal(d)
    source = CoalitionSampler(
        n_players=d,
        sampling_weights=q / q.sum(),
        pairing_trick=paired,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        source.sample(n)
    masks = source.coalitions_matrix @ (1 << np.arange(d))
    return masks, source


def sobol_draw(d, n, seed, p=0.8):
    # Same size-stratified product estimator as frontier_methods._sample_sobol.
    degree = _degrees(d)
    rng = np.random.default_rng(seed)
    if n < d + 1:
        masks = (rng.random((n, d)) < p) @ (1 << np.arange(d))
        return masks, None
    size = np.bincount(degree)
    mass = size * p ** np.arange(d + 1) * (1 - p) ** np.arange(d, -1, -1)
    count = np.ones(d + 1, dtype=int)
    for _ in range(n - d - 1):
        count[np.argmax(np.where(count < size, mass / (count + 1), -1))] += 1
    masks = np.concatenate(
        [
            rng.choice(np.flatnonzero(degree == k), c, replace=False)
            for k, c in enumerate(count)
        ]
    )
    return masks, np.repeat(mass / count, count)


def affordable(B, keys, validation, draw):
    """Choose the largest affordable design using only physical input identities."""
    all_ids = len(np.unique(keys))
    if B >= all_ids:
        return len(keys)
    fixed = np.unique(np.r_[keys[validation], keys[-1]])
    if len(fixed) > B:
        return 0

    # Different sizes can draw different validation overlaps. Their paid cost
    # can decrease as size increases, so binary search may skip a valid fit.
    for size in range(len(keys) - 1, 1, -1):
        if len(np.union1d(fixed, keys[draw(size)[0]])) <= B:
            return size
    return 0


def faithful_predictions(y, masks, source, d, seed):
    # The pinned estimator's matrix and finite boundary weights, solved for all
    # channels. Supplying size weights is part of RegressionFSII's public API.
    import shapiq
    from shapiq.approximator.regression.base import _get_regression_matrices

    baseline = y[np.flatnonzero(masks == 0)[0]]
    bits = source.coalitions_matrix
    for order in range(1, d + 1):
        if sum(comb(d, j) for j in range(order + 1)) > len(masks):
            break
        est = shapiq.RegressionFSII(
            n=d, max_order=order, sampling_weights=proposal(d), random_state=seed
        )
        X, W = _get_regression_matrices(
            est._init_kernel_weights(1),
            est._get_regression_coefficient_weights(order, "FSII"),
            source.sampling_adjustment_weights,
            bits,
            order,
            d,
        )
        if np.linalg.matrix_rank(X) < X.shape[1]:
            break
        root = np.sqrt(W)[:, None]
        coef = np.linalg.lstsq(root * X, root * (y - baseline), rcond=None)[0]
        coef[est.interaction_lookup[()]] = baseline
        ids = np.asarray(
            [
                sum(1 << j for j in s)
                for s in sorted(est.interaction_lookup, key=est.interaction_lookup.get)
            ]
        )
        yield order, _decode_cube(d, ids, coef, "subset", 0.8)


def svarm_predictions(y, source, d, seed):
    import shapiq

    est = shapiq.SVARMIQ(
        n=d, max_order=d, index="k-SII", sampling_weights=proposal(d), random_state=seed
    )
    est._sampler = source
    terms = sorted(est.interaction_lookup, key=est.interaction_lookup.get)
    ids = np.asarray([sum(1 << j for j in s) for s in terms])
    sii = _monte_carlo_sii(est, y, terms, stratified=True)
    for k in range(1, d + 1):
        end = sum(comb(d, j) for j in range(k + 1))
        coef = _aggregate_ksii(sii[:end], ids[:end], k)
        yield k, _decode_cube(d, ids[:end], coef, "subset", 0.8)


def sobol_predictions(y, masks, weights, d, p=0.8):
    ids = np.arange(1 << d)
    degree = _degrees(d)
    if len(np.unique(masks)) == len(ids):
        full = product_coefficients(y[np.argsort(masks)], p)
    elif weights is None:
        full = _product_design(masks, ids, p).T @ (y - y.mean(axis=0)) / (len(y) - 1)
        full[0] = y.mean(axis=0)
    else:
        full = _product_design(masks, ids, p).T @ (weights[:, None] * (y - y[-1]))
        full[0] += y[-1]
    for k in range(1, d + 1):
        selected = ids[degree <= k]
        yield k, _decode_cube(d, selected, full[selected], "product", p)


def predict(method, d, masks, spec, acquired, seed, minimum_norm=False):
    full = len(np.unique(masks)) == 1 << d
    if method == "sobol":
        yield from sobol_predictions(acquired, masks, spec, d)
    elif full:
        y = acquired[np.argsort(masks)]
        if method == "kernel":
            for k, _, prediction in solve(y):
                yield k, prediction
        else:
            for k in range(1, d + 1):
                ids, c = _exact_index(
                    y, d, k, "FSII" if method == "faithful" else "k-SII"
                )
                yield k, _decode_cube(d, ids, c, "subset", 0.8)
    elif method == "kernel":
        adjust = spec.sampling_adjustment_weights.copy()
        sampled = spec.is_coalition_sampled
        if np.any(sampled):
            adjust[sampled] *= spec.coalitions_counter[sampled].sum() / sampled.sum()
        yield from wls(d, masks, adjust, acquired, _cached_geometry(d), d, minimum_norm)
    elif method == "faithful":
        yield from faithful_predictions(acquired, masks, spec, d, seed)
    elif method == "svarm":
        yield from svarm_predictions(acquired, spec, d, seed)
