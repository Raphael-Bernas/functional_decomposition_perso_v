"""Vector-output extensions for two pinned shapiq 1.4.1 k-SII estimators.

The native estimator runs the first output. Its sampled coalitions are shared
with the remaining outputs. KernelSHAP-IQ solves the same sequence of weighted
regressions. SVARM-IQ uses the same stratified Monte Carlo weights.
"""

from math import comb

import numpy as np
from scipy.special import bernoulli, binom

from compare_shap import UnidentifiableDesign


CLASSES = {'shapiq_kernel': 'KernelSHAPIQ', 'shapiq_svarm': 'SVARMIQ'}


def _kernel_design(estimator):
    from shapiq.approximator.regression.base import _get_regression_matrices

    sampler = estimator._sampler
    k = estimator.max_order
    matrix, _ = _get_regression_matrices(
        estimator._init_kernel_weights(1), estimator._get_regression_coefficient_weights(k, 'SII'),
        sampler.sampling_adjustment_weights, sampler.coalitions_matrix, k, estimator.n,
    )
    start = 1
    stages = []
    for degree in range(1, k + 1):
        width = comb(estimator.n, degree)
        design = matrix[:, start:start + width]
        start += width
        # Above half the player count, orders >=3 use only the analytic border
        # correction. The weighted regression then has an identically zero RHS.
        has_regression = degree <= 2 or 2 * degree <= estimator.n
        if has_regression and np.linalg.matrix_rank(design) < width:
            raise UnidentifiableDesign(f'KernelSHAP-IQ degree {degree} design is rank deficient')
        weights = estimator._init_kernel_weights(degree)[sampler.coalitions_size]
        weights *= sampler.sampling_adjustment_weights
        stages.append((design, weights))
    return stages


def _kernel_sii(estimator, flat, stages):
    sampler = estimator._sampler
    sizes = sampler.coalitions_size
    baseline = flat[sampler.empty_coalition_index]
    residual = flat - baseline
    blocks = [baseline[None]]
    for degree, (design, weights) in enumerate(stages, 1):
        target = residual
        if degree > 2:
            border = (sizes < degree) | (sizes > estimator.n - degree)
            boundary_weights = estimator._get_ground_truth_sii_weights(sampler.coalitions_matrix[border], degree)
            boundary = boundary_weights.T @ residual[border]
            target = residual.copy()
            target[border] = 0

        # The library uses normal equations, with a square-root WLS fallback.
        # NumPy's multiple-right-hand-side solve reuses the same factorization.
        weighted_design = weights[:, None] * design
        try:
            scores = np.linalg.solve(design.T @ weighted_design, weighted_design.T @ target)
        except np.linalg.LinAlgError:
            root = np.sqrt(weights)[:, None]
            scores = np.linalg.lstsq(root * design, root * target, rcond=None)[0]
        if degree > 2:
            scores += boundary
        blocks.append(scores)
        residual = residual - design @ scores
    return np.concatenate(blocks)


def _svarm_sii(estimator, flat, masks, support):
    sampler = estimator._sampler
    sizes = sampler.coalitions_size
    sampled = sampler.is_coalition_sampled
    counts = sampler.coalitions_counter
    n = estimator.n
    standard = estimator._get_standard_form_weights('SII')
    cardinality = np.array([s.bit_count() for s in range(1 << n)])
    linear = np.zeros((len(support), len(masks)))
    for i, mask in enumerate(support[1:], 1):
        degree = int(mask).bit_count()
        intersection = masks & mask
        intersection_size = cardinality[intersection]
        # SVARM-IQ strata use both the *exact subset* in the intersection and
        # the coalition's size. Their population counts are binomial.
        stratum = (sizes << n) + intersection
        _, inverse = np.unique(stratum, return_inverse=True)
        sampled_counts = np.bincount(inverse, weights=counts * sampled)
        adjustments = counts.astype(float)
        adjustments[sampled] *= (binom(n-degree, sizes[sampled]-intersection_size[sampled])
                                 / sampled_counts[inverse[sampled]])
        linear[i] = standard[degree, sizes, intersection_size] * adjustments
    baseline = flat[sampler.empty_coalition_index]
    sii = linear @ (flat - baseline)
    sii[0] = baseline
    return sii


def _aggregate_ksii(sii, support, k):
    """shapiq's SII-to-k-SII Bernoulli aggregation, shared over response columns."""
    sizes = np.array([int(mask).bit_count() for mask in support])
    subset = (support[:, None] & support) == support[:, None]
    weights = bernoulli(k)[np.maximum(0, sizes[None, :] - sizes[:, None])] * subset
    values = weights @ sii
    values[0] = sii[0]
    return values


def fit_sampled_ksii(method, game, n, k, budget, seed, shapiq, evaluate):
    estimator = getattr(shapiq, CLASSES[method])(n=n, max_order=k, index='k-SII', random_state=seed)
    data = None
    stages = None
    game_seconds = 0.

    def first_channel(coalitions):
        nonlocal data, stages, game_seconds
        if method == 'shapiq_kernel':
            stages = _kernel_design(estimator)
        data, game_seconds = evaluate(game, coalitions)
        return data.reshape(len(data), -1)[:, 0]

    native_fit = estimator.approximate(budget=budget, game=first_channel)
    subsets = sorted(estimator.interaction_lookup, key=estimator.interaction_lookup.get)
    support = np.array([sum(1 << i for i in subset) for subset in subsets])
    flat = data.reshape(len(data), -1)
    values = np.empty((len(support), flat.shape[1]))
    values[:, 0] = [native_fit[subset] for subset in subsets]
    masks = estimator._sampler.coalitions_matrix @ (1 << np.arange(n))
    if flat.shape[1] > 1:
        if method == 'shapiq_kernel':
            sii = _kernel_sii(estimator, flat[:, 1:], stages)
        else:
            sii = _svarm_sii(estimator, flat[:, 1:], masks, support)
        values[:, 1:] = _aggregate_ksii(sii, support, k)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite coefficients from {CLASSES[method]}')
    order = np.argsort(support)
    info = dict(backend='shapiq.'+CLASSES[method]+'/shared-design', coalitions=len(masks),
                sampled_masks=masks.tolist(), game_seconds=game_seconds, exact=not native_fit.estimated)
    return support[order], values[order].reshape((len(order),) + data.shape[1:]), info
