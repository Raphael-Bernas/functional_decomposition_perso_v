"""Finite-game and sampled comparator fits for the local reconstruction benchmark.

A game takes integer retained-position masks and returns [masks, outputs]. Its
caller owns the cold physical-input cache and enforces the physical budget.
Here `budget` counts coalition design points, which can have unequal LM costs.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from math import comb, sqrt
from time import perf_counter

import numpy as np

from compare_shap import InvalidEstimate, UnidentifiableDesign, fit_shapiq
from compare_shap_sampled import coalition_ids


@lru_cache(maxsize=32)
def _degrees(d):
    return np.fromiter((i.bit_count() for i in range(1 << d)), dtype=np.int16)


def _masks(values, d):
    out = np.asarray(list(values), dtype=np.int64)
    if out.ndim != 1 or np.any((out < 0) | (out >= (1 << d))):
        raise ValueError('Coalition masks must be integers in [0, 2**d)')
    return out


def _validate(d, order, p):
    if not 1 <= order <= d <= 16 or not 0 < p < 1:
        raise ValueError('Local frontier supports 1 <= order <= d <= 16 and 0 < p < 1')


def _output(game, masks):
    out = np.asarray(game([int(mask) for mask in masks]), dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] != len(masks) or not np.isfinite(out).all():
        raise InvalidEstimate('Game must return finite [coalitions, output channels]')
    return out


def product_coefficients(values, p=.8):
    """All coefficients of the orthonormal Bernoulli(p) tensor-product basis."""
    out = np.array(values, dtype=float, copy=True, order='C')
    if out.ndim not in (1, 2) or not len(out) or len(out) & (len(out)-1) or not 0 < p < 1:
        raise ValueError('Expected a complete power-of-two cube and 0 < p < 1')
    for i in range(len(out).bit_length()-1):
        block = out.reshape(-1, 2, 1 << i, 1 if out.ndim == 1 else out.shape[-1])
        first = block[:, 0].copy()
        high = block[:, 1]
        block[:, 0] = (1-p)*first + p*high
        block[:, 1] = sqrt(p*(1-p))*(high-first)
    return out


def _decode_cube(d, support, coeff, basis, p):
    out = np.zeros((1 << d, coeff.shape[1]))
    out[support] = coeff
    for i in range(d):
        block = out.reshape(-1, 2, 1 << i, out.shape[-1])
        if basis == 'subset':
            block[:, 1] += block[:, 0]
        else:
            low = block[:, 0].copy()
            high = block[:, 1]
            block[:, 0] = low - sqrt(p/(1-p))*high
            block[:, 1] = low + sqrt((1-p)/p)*high
    return out


def _product_design(masks, support, p):
    # Number of ones and zeros among the members of each product term.
    degree = _degrees(max(1, int(max(masks.max(initial=0), support.max(initial=0))).bit_length()))
    ones = degree[masks[:, None] & support]
    zeros = degree[support] - ones
    return np.power(sqrt((1-p)/p), ones) * np.power(-sqrt(p/(1-p)), zeros)


@dataclass
class FrontierExplanation:
    d: int
    p: float
    support: np.ndarray
    coefficients: np.ndarray
    basis: str
    info: dict
    raw_cube: np.ndarray | None = None

    def subset(self, keep_indices):
        """Retain the selected *row indices* and always keep the intercept."""
        index = np.unique(np.r_[np.flatnonzero(self.support == 0), np.asarray(keep_indices, dtype=int)])
        return replace(self, support=self.support[index], coefficients=self.coefficients[index])

    def predict(self, masks):
        masks = _masks(masks, self.d)
        size = 1 << self.d
        if len(masks)*len(self.support) > self.d*size:
            return _decode_cube(self.d, self.support, self.coefficients, self.basis, self.p)[masks]
        if self.basis == 'subset':
            design = masks[:, None] & self.support == self.support
        else:
            design = _product_design(masks, self.support, self.p)
        return design @ self.coefficients

    def raw_predict(self, masks):
        if self.raw_cube is None:
            raise ValueError('Only ProxySHAP supplies raw surrogate predictions')
        return self.raw_cube[_masks(masks, self.d)]

    def common_basis(self):
        """Represent this fitted predictor on the *same* local orthonormal basis."""
        if self.basis == 'product':
            return self
        cube = _decode_cube(self.d, self.support, self.coefficients, self.basis, self.p)
        coeff = product_coefficients(cube, self.p)
        return replace(self, support=np.arange(len(cube)), coefficients=coeff, basis='product')


def _sobol_summary(coefficients, d):
    energies = np.square(coefficients).sum(axis=1)
    energies[0] = 0
    total = float(energies.sum())
    degrees = _degrees(d)
    shares = energies / total if total else np.zeros_like(energies)
    ids = np.arange(len(energies))
    return dict(variance=total,
                first=[float(shares[1 << j]) if total else None for j in range(d)],
                total=[float(shares[(ids & (1 << j)) > 0].sum()) if total else None for j in range(d)],
                by_order=np.bincount(degrees, weights=energies, minlength=d+1).tolist(),
                best_degree_relative_error=[float(shares[degrees > r].sum()) if total else None for r in range(d+1)])


@lru_cache(maxsize=256)
def _unanimity_weights(d, order, index):
    """Weight received by a j-subset of an m-player unanimity game."""
    from scipy.special import bernoulli
    from shapiq.game_theory.moebius_converter import _fsii_distribution_weight
    b = bernoulli(order)
    weight = np.zeros((d+1, order+1))
    for m in range(order+1, d+1):
        for j in range(1, order+1):
            if index == 'FSII':
                weight[m, j] = _fsii_distribution_weight(m, j, order)
            else:
                # SII of each h-subset is 1/(m-h+1); k-SII is its Bernoulli aggregation.
                weight[m, j] = sum(comb(m-j, h-j)*b[h-j]/(m-h+1) for h in range(j, order+1))
    return weight


def _exact_index(table, d, order, index):
    """Exact Moebius conversion, with one superset transform per source degree."""
    degrees = _degrees(d)
    width = table.shape[1]
    dividends = table.copy()
    for i in range(d):
        block = dividends.reshape(-1, 2, 1 << i, width)
        block[:, 1] -= block[:, 0]
    ids = np.flatnonzero(degrees <= order)
    coeff = dividends[ids].copy()
    weights = _unanimity_weights(d, order, index)
    for level in range(order+1, d+1):
        source = np.zeros_like(table)
        source[degrees == level] = dividends[degrees == level]
        for i in range(d):
            block = source.reshape(-1, 2, 1 << i, width)
            block[:, 0] += block[:, 1]
        coeff += weights[level, degrees[ids], None]*source[ids]
    return ids, coeff


def _sample_sobol(game, d, order, budget, seed, p):
    ids = np.flatnonzero(_degrees(d) <= order)
    rng = np.random.default_rng(seed)
    if budget < d+1:
        # Too few design points for all size strata. Leave-one-out centering gives
        # unbiased nonconstant coefficients and zero for a constant response.
        masks = (rng.random((budget, d)) < p) @ (1 << np.arange(d))
        distinct, inverse = np.unique(masks, return_inverse=True)
        y = _output(game, distinct)[inverse]
        design = _product_design(masks, ids, p)
        coeff = design.T @ (y-y.mean(axis=0)) / (budget-1)
        coeff[0] = y.mean(axis=0)
        return ids, coeff, dict(backend='iid_product_monte_carlo', coalitions=len(distinct), draws=budget)
    # Stratify the product measure by number of retained positions and sample
    # uniformly without replacement within each stratum. Endpoint-centering is
    # free (endpoints are strata), keeps constants exact, and reduces MC noise.
    sizes = np.asarray([comb(d, s) for s in range(d+1)])
    mass = sizes*p**np.arange(d+1)*(1-p)**np.arange(d, -1, -1)
    counts = np.ones(d+1, dtype=int)
    for _ in range(budget-d-1):
        priority = np.where(counts < sizes, mass/(counts+1), -1)
        counts[priority.argmax()] += 1
    draws = [rng.choice(np.flatnonzero(_degrees(d) == s), n, replace=False) for s, n in enumerate(counts)]
    masks = np.concatenate(draws)
    y = _output(game, masks)
    baseline = y[-1]
    weights = np.repeat(mass/counts, counts)
    # Bound design memory for games near the pilot dimension ceiling.
    coeff = np.zeros((len(ids), y.shape[1]))
    for start in range(0, len(masks), 128):
        part = slice(start, start+128)
        design = _product_design(masks[part], ids, p)
        coeff += design.T @ (weights[part, None]*(y[part]-baseline))
    coeff[0] += baseline
    return ids, coeff, dict(backend='size_stratified_product_monte_carlo', coalitions=len(masks),
                            stratum_counts=counts.tolist(), sampled_masks=masks.tolist())


def _library_sample(method, d, order, game, budget, seed):
    import shapiq
    from compare_shap import SHAPIQ_VERSION, _sample_fsii
    from compare_shap_sampled import _aggregate_ksii, _monte_carlo_sii
    if version('shapiq') != SHAPIQ_VERSION:
        raise RuntimeError(f'These sampled estimators require shapiq=={SHAPIQ_VERSION}')
    def boolean_game(bits):
        return _output(game, coalition_ids(bits))
    if method == 'kernel':
        return fit_shapiq('shapiq_kernel', d, order, boolean_game, budget=budget, seed=seed)
    if method == 'faithful':
        # Even on the saturated design this arm times the weighted regression.
        return _sample_fsii(boolean_game, d, order, budget, seed, shapiq)
    # The upstream scalar implementation visits each possible intersection
    # stratum, including empty ones. Grouping observed strata gives identical
    # weights and applies them to all output columns in one multiplication.
    estimator = shapiq.SVARMIQ(n=d, max_order=order, index='k-SII', random_state=seed)
    estimator._sampler.sample(budget)
    masks = coalition_ids(estimator._sampler.coalitions_matrix)
    values = _output(game, masks)
    subsets = sorted(estimator.interaction_lookup, key=estimator.interaction_lookup.get)
    support = np.array([sum(1 << bit for bit in subset) for subset in subsets])
    sii = _monte_carlo_sii(estimator, values, subsets, stratified=True)
    coeff = _aggregate_ksii(sii, support, order)
    sort = np.argsort(support)
    return support[sort], coeff[sort], dict(backend='shapiq.SVARMIQ/vectorized stratified weights',
            index='k-SII', version=SHAPIQ_VERSION, coalitions=len(masks), sampled_masks=masks)


def fit_comparator(method, d, order, game, *, budget=None, seed=0, p=.8):
    """Fit one comparator without consulting audit responses. budget=None is table A."""
    _validate(d, order, p)
    if method not in ('kernel', 'svarm', 'exact_ksii', 'faithful', 'sobol', 'proxyshap'):
        raise ValueError(f'Unknown local frontier comparator {method}')
    if budget is not None and not 2 <= budget <= (1 << d):
        raise UnidentifiableDesign(f'Coalition budget must be in [2, {1 << d}]')
    begin = perf_counter()
    is_complete = budget is None or budget == 1 << d
    basis = 'product' if method == 'sobol' else 'subset'
    raw_cube = None
    if method == 'proxyshap':
        from frontier_proxy import fit_proxy
        support, coeff, raw_cube, info = fit_proxy(d, order, game, budget or (1 << d), seed)
    elif budget is None or (is_complete and method in ('sobol', 'exact_ksii')):
        table = _output(game, range(1 << d))
        support = np.flatnonzero(_degrees(d) <= order)
        info = dict(coalitions=len(table), game_exact=True)
        if method == 'sobol':
            full = product_coefficients(table, p)
            coeff = full[support]
            info.update(backend='exact Bernoulli product ANOVA', sobol=_sobol_summary(full, d))
        else:
            index = 'FSII' if method == 'faithful' else 'k-SII'
            support, coeff = _exact_index(table, d, order, index)
            info.update(backend='exact finite-game Moebius conversion', index=index,
                        shared_target=['kernel','svarm'] if index == 'k-SII' else ['faithful'])
    elif method == 'sobol':
        support, coeff, info = _sample_sobol(game, d, order, budget, seed, p)
    elif method == 'exact_ksii':
        raise UnidentifiableDesign('Exact k-SII requires the complete finite game')
    else:
        support, coeff, info = _library_sample(method, d, order, game, budget, seed)
    if not np.isfinite(coeff).all():
        raise InvalidEstimate(f'Nonfinite coefficients from {method}')
    info.update(method=method, solver_input='complete' if is_complete else 'sampled',
                requested_order=order, coalition_budget=budget, fit_elapsed_seconds=perf_counter()-begin)
    return FrontierExplanation(d, p, support, coeff, basis, info, raw_cube)


def interpreto_sensitivities(game, d, *, samples=32, seed=0, p=.8, wheel=None):
    """Paid matched-game pick/freeze design and *official* Interpreto 0.5.2 estimator.

    Returns rankings only, both per output and averaged with output-variance
    weights. For p=.5 this is the original fair-selector mask distribution.
    """
    import torch
    from scipy.stats import qmc
    from compare_interpreto import VERSION, WHEEL_SHA256, _load_estimator, prepare_interpreto
    if samples < 2 or samples & (samples-1) or not 0 < p < 1:
        raise ValueError('Use a base sample count equal to a power of two >= 2 and 0 < p < 1')
    module = _load_estimator(prepare_interpreto(wheel=wheel))
    begin = perf_counter()
    u = qmc.Sobol(2*d, scramble=True, seed=seed).random_base2(samples.bit_length()-1)
    a, b = np.split(u.astype(np.float32) < p, 2, axis=1)
    masks = [a, b]
    for i in range(d):
        hybrid = a.copy()
        hybrid[:, i] = b[:, i]
        masks.append(hybrid)
    requested = np.asarray(coalition_ids(np.concatenate(masks)))
    distinct, inverse = np.unique(requested, return_inverse=True)
    outcomes = torch.from_numpy(_output(game, distinct)[inverse])
    weights = outcomes[:samples].var(dim=0).numpy()
    record = dict(version=VERSION, wheel_sha256=WHEEL_SHA256, base_samples=samples,
                  design_rows=len(requested), coalitions=len(distinct), p=p,
                  backend='official Interpreto SobolAggregator on matched game',
                  per_output={}, vector={}, variance_by_output=weights.tolist())
    for kind in ('first','total'):
        estimator = module.SobolAggregator(samples, getattr(module.SobolIndicesOrders, kind.upper()+'_ORDER'))
        scores = estimator.aggregate(outcomes, torch.empty(0)).numpy()
        record['per_output'][kind] = scores.tolist()
        record['vector'][kind] = (np.average(scores, axis=0, weights=weights).tolist()
                                  if weights.sum() > 0 else [None]*d)
    record['elapsed_seconds'] = perf_counter()-begin
    return record
