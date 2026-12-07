"""shapiq 1.4.1 interaction indices on a finite donor-averaged coalition game.

The leading axis is the coalition. All remaining axes (outputs, and optionally
independent foreground rows) are fitted together. Integer masks use group 0 as
the least significant bit. For FSII, the subset-sum decoder is its faithful
polynomial. For k-SII it is an explicit scoring convention for the allocations.
"""

from math import comb
from time import perf_counter

import numpy as np


SHAPIQ_VERSION = '1.4.1'
INDICES = {'shapiq_ksii': 'k-SII', 'shapiq_fsii': 'FSII'}
SAMPLED_KSII = ('shapiq_kernel', 'shapiq_svarm')


class UnidentifiableDesign(ValueError):
    """The coalition budget or actual sampled design cannot identify this fit."""


class InvalidEstimate(ArithmeticError):
    """Finite game outputs produced nonfinite estimator coefficients or predictions."""


def _boolean_masks(indices, n):
    return ((indices[:, None] >> np.arange(n)) & 1).astype(bool)


def _values(game, coalitions):
    start = perf_counter()
    values = np.asarray(game(coalitions), dtype=np.float64)
    elapsed = perf_counter() - start
    if values.ndim == 0 or len(values) != len(coalitions) or not np.isfinite(values).all():
        raise ValueError('The game must return finite outputs with one entry per coalition')
    return values, elapsed


def _weights(shapiq, converter, n, k, index):
    # Linearity and permutation symmetry reduce the conversion to one official
    # library call per higher degree. Every m-way unanimity game contributes
    # the same amount to each j-element subset of its m participating players.
    weights = np.zeros((n + 1, k + 1))
    for degree in range(k + 1, n + 1):
        highest = tuple(range(degree))
        unit = shapiq.InteractionValues(
            {(): 0.0, highest: 1.0}, index='Moebius', min_order=0, max_order=n,
            n_players=n, estimated=False, baseline_value=0.0,
        )
        allocation = converter(unit)(index=index, order=k)
        for size in range(1, k + 1):
            weights[degree, size] = allocation[tuple(range(size))]
    return weights


def _exact(game, n, k, index, shapiq, converter):
    indices = np.arange(1 << n, dtype=np.int64)
    size = np.fromiter((i.bit_count() for i in range(len(indices))), dtype=int)
    support = indices[size <= k]
    values, game_seconds = _values(game, _boolean_masks(indices, n))
    shape = values.shape[1:]
    dividends = values.reshape(len(indices), -1).copy()
    for bit in range(n):
        block = dividends.reshape(-1, 2, 1 << bit, dividends.shape[1])
        block[:, 1] -= block[:, 0]
    # Order-k indices reproduce each low-degree monomial; only dividends of
    # degree above k need redistribution. A superset zeta transform sums their
    # contributions at all lower-order masks without a dense 2^n-by-2^n matrix.
    coefficients = dividends[support].copy()
    weights = _weights(shapiq, converter, n, k, index)
    for degree in range(k + 1, n + 1):
        sums = np.zeros_like(dividends)
        source = size == degree
        sums[source] = dividends[source]
        for bit in range(n):
            block = sums.reshape(-1, 2, 1 << bit, sums.shape[1])
            block[:, 0] += block[:, 1]
        coefficients += weights[degree, size[support], None] * sums[support]
    info = dict(backend='shapiq.MoebiusConverter/vectorized', coalitions=len(indices),
                game_seconds=game_seconds, exact=True)
    return support, coefficients.reshape((len(support),) + shape), info


def _sample_fsii(game, n, k, budget, seed, shapiq):
    # In 1.4.1 the approximation API is scalar. Retain its own sample,
    # regression matrix and weights to solve additional RHS simultaneously.
    from shapiq.approximator.regression.base import _get_regression_matrices
    from compare_shap_sampled import coalition_ids

    columns = sum(comb(n, size) for size in range(k + 1))
    if budget < columns:
        raise UnidentifiableDesign(f'FSII degree {k} requires at least {columns} coalitions')
    estimator = shapiq.RegressionFSII(n=n, max_order=k, random_state=seed)
    matrix = weights = values = None
    game_seconds = 0.0

    def first_channel(coalitions):
        nonlocal matrix, weights, values, game_seconds
        matrix, weights = _get_regression_matrices(
            kernel_weights=estimator._init_kernel_weights(1),
            regression_coefficient_weight=estimator._get_regression_coefficient_weights(k, 'FSII'),
            sampling_adjustment_weights=estimator._sampler.sampling_adjustment_weights,
            coalitions_matrix=coalitions, max_order=k, n=n,
        )
        rank = np.linalg.matrix_rank(matrix)
        if rank != columns:
            raise UnidentifiableDesign(f'Sampled design rank {rank} for {columns} FSII coefficients')
        values, game_seconds = _values(game, coalitions)
        return values.reshape(len(values), -1)[:, 0]

    reference = estimator.approximate(budget=budget, game=first_channel)
    support = np.empty(columns, dtype=np.int64 if n < 64 else object)
    scalar = np.empty(columns, dtype=np.float64)
    for interaction, column in estimator.interaction_lookup.items():
        support[column] = sum(1 << i for i in interaction)
        scalar[column] = reference[interaction]

    flat = values.reshape(len(values), -1)
    coefficients = np.empty((columns, flat.shape[1]), dtype=np.float64)
    coefficients[:, 0] = scalar
    if flat.shape[1] > 1:
        baseline = flat[estimator._sampler.empty_coalition_index, 1:]
        # Weighted least squares with multiple right-hand sides. The sqrt form
        # avoids squaring the condition number in the library's normal equations.
        root_weight = np.sqrt(weights)[:, None]
        coefficients[:, 1:] = np.linalg.lstsq(
            root_weight * matrix, root_weight * (flat[:, 1:] - baseline), rcond=None,
        )[0]
        coefficients[estimator.interaction_lookup[()], 1:] = baseline
    order = np.argsort(support)
    sample = estimator._sampler.coalitions_matrix
    info = dict(backend='shapiq.RegressionFSII/shared-design', coalitions=len(sample),
                sampled_masks=coalition_ids(sample),
                game_seconds=game_seconds, exact=False, design_rank=columns)
    return support[order], coefficients[order].reshape((columns,) + values.shape[1:]), info


def fit_shapiq(method, n_groups, order, game, *, budget=None, seed=0):
    """Fit the specified index at one order. Count each queried coalition once.

    `game(bool_masks)` returns [coalitions, ...] values. Returns integer
    support masks, coefficients [terms, ...], and timing/evaluation metadata.
    Set budget to None for either exact index, or choose an explicit budget
    for KernelSHAP-IQ and SVARM-IQ. The sampled regression arms reject a
    rank-deficient design before evaluating the model.
    """
    if method not in (*INDICES, *SAMPLED_KSII) or not 1 <= order <= n_groups:
        raise ValueError('Choose a supported shapiq index and an order between 1 and n_groups')
    from importlib.metadata import version

    start = perf_counter()
    if version('shapiq') != SHAPIQ_VERSION:
        raise RuntimeError(f'This study validates shapiq=={SHAPIQ_VERSION}')
    import shapiq
    from shapiq.game_theory import MoebiusConverter

    after_import = perf_counter()
    if method in SAMPLED_KSII:
        from compare_shap_sampled import fit_sampled_ksii

        if budget is None or not 2 <= budget <= (1 << n_groups):
            raise ValueError('Sampled k-SII requires a budget between two and the cube size')
        support, coefficients, info = fit_sampled_ksii(
            method, game, n_groups, order, budget, seed, shapiq, _values)
    elif budget is None or budget >= (1 << n_groups):
        support, coefficients, info = _exact(game, n_groups, order, INDICES[method], shapiq, MoebiusConverter)
    elif method == 'shapiq_fsii':
        support, coefficients, info = _sample_fsii(game, n_groups, order, budget, seed, shapiq)
    else:
        raise UnidentifiableDesign('This exact k-SII arm requires the complete coalition grid')
    stop = perf_counter()
    info.update(index=INDICES.get(method, 'k-SII'), order=order, version=SHAPIQ_VERSION,
                import_seconds=after_import - start, fit_seconds=stop - after_import - info['game_seconds'],
                total_seconds=stop - start)
    return support, coefficients, info
