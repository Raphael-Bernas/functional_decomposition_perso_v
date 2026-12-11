"""One epsilon-driven anchored lattice, with paid checkpoints and exact order readouts."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from math import comb, isfinite
from time import monotonic

import numpy as np

from fair_oracle import FairDonorGame, FairRowOracle
from lattice import BudgetStop, _energy, _group_columns, _hybrid_layout, _Oracle, _PointCache, _token_rows
from lattice import _variance, submasks
from scaling_eval import FitExpired, FitLimit, bits


class _SharedPointCache:
    """Consult the recipient/search cache *before* packing full model batches."""

    capacity = 1  # Enable the lattice oracle's lookup path; storage is owned by the meter.

    def __init__(self, meter):
        self.table = meter.table

    def get(self, key):
        return self.table.get(key)

    def put(self, key, value):
        # FairRowOracle has just stored this exact output.
        pass


def _counted_mean(outputs, counts, denominator):
    """Match the reference's sorted accumulation for each recipient or donor."""
    rows, targets = np.nonzero(counts)
    weights = counts[rows, targets]
    contributions = outputs[rows]
    repeated = weights != 1
    result = np.zeros((counts.shape[1], outputs.shape[1]), dtype=outputs.dtype)
    if repeated.any():
        # NumPy 1.x/2.x disagree on int64-scalar × float32-array promotion.
        # Preserve the reference's multiplication and per-addition result dtype.
        product_dtype = (np.int64(weights.max()) * outputs[0]).dtype
        if product_dtype != outputs.dtype:
            for i, t, n in zip(rows, targets, weights):
                result[t] += outputs[i] if n == 1 else n * outputs[i]
            return result / denominator
        contributions[repeated] *= weights[repeated].astype(outputs.dtype)[:, None]
    # Each recipient sees its sorted unique rows exactly once, in reference order.
    np.add.at(result, targets, contributions)
    return result / denominator


def _validated(anchors, recipients, groups):
    a, x = _token_rows(anchors), _token_rows(recipients)
    groups = tuple(tuple(g) for g in groups)
    columns = [p for g in groups for p in g]
    if (not groups or not all(groups) or len(set(columns)) != len(columns) or
            any(not isinstance(p, (int, np.integer)) or p < 0 or p >= a.shape[1] for p in columns)):
        raise ValueError('Expected disjoint nonempty groups of valid token positions')
    fixed = sorted(set(range(a.shape[1])).difference(columns))
    if (x.shape[1] != a.shape[1] or np.any(a[:, fixed] != a[0, fixed]) or
            np.any(x[:, fixed] != a[0, fixed])):
        raise ValueError('All sequences must agree on every fixed token')
    return a, x, groups


def _orders(support, orders, dimension):
    max_degree = max(s.bit_count() for s in support)
    values = list(range(1, max_degree + 1)) if orders is None else list(orders)
    if not values and orders is None:
        values = [0]
    if any(not isinstance(r, (int, np.integer)) or r < 0 or r > dimension for r in values):
        raise ValueError('Reconstruction order outside dimension')
    return sorted(set(int(r) for r in values))


def _predictions(support, values, probes, orders, walsh=False, cumulative_seconds=None):
    """Order slices in one pass over terms. m=1 selects the recipient."""
    started = monotonic()
    result = {}
    prediction = np.zeros((len(probes), *values.shape[1:]), dtype=values.dtype)
    blocks = {}
    for j, mask in enumerate(support):
        blocks.setdefault(mask.bit_count(), []).append(j)
    last = -1
    for order in orders:
        for degree in sorted(k for k in blocks if last < k <= order):
            indices = blocks[degree]
            for start in range(0, len(indices), 128):
                ids = indices[start:start+128]
                terms = [support[j] for j in ids]
                if walsh:
                    # Product of 2m_i−1 over each term.
                    design = [[1-2*((s & ~m).bit_count() % 2) for s in terms] for m in probes]
                else:
                    design = [[(s & m) == s for s in terms] for m in probes]
                weights = np.asarray(design, dtype=values.dtype).reshape(len(probes),len(ids))
                prediction += (weights @ values[ids].reshape(len(ids), -1)).reshape(prediction.shape)
        result[order] = prediction.copy()
        if cumulative_seconds is not None:
            cumulative_seconds[order] = monotonic()-started
        last = order
    return result


def _ksii(support, values, index, probes, orders):
    """Analytic k-SII allocations of an already estimated anchored polynomial."""
    start = monotonic()
    sii = np.zeros_like(values)
    blocks = {}
    for i, mask in enumerate(support[1:], 1):
        order = mask.bit_count()
        blocks.setdefault(order, []).append(i)
        # A unanimity term on U contributes 1/(|U|-|T|+1) to SII(T), for T⊆U.
        for lower in submasks(mask):
            if lower:
                sii[index[lower]] += values[i] / (order-lower.bit_count()+1)
    transform_seconds = monotonic()-start
    start = monotonic()
    bernoulli = [Fraction(1)]
    for n in range(1, max(blocks, default=0)+1):
        bernoulli.append(-sum(comb(n+1,j)*b for j,b in enumerate(bernoulli))/(n+1))
    result, cumulative = {}, {}
    p = np.broadcast_to(values[0], (len(probes),*values.shape[1:])).copy()
    previous = 0
    for order in orders:
        for degree in sorted(k for k in blocks if previous < k <= order):
            # h intersecting tokens contain C(h,j) included j-subsets. Official
            # k-SII gives each corresponding signed SII term Bernoulli weight B_(k-j)
            # when adding its degree-k stage, keeping the empty baseline untouched.
            weights = np.array([float(sum(comb(h,j)*bernoulli[degree-j] for j in range(1,h+1)))
                                for h in range(degree+1)])
            for first in range(0,len(blocks[degree]),128):
                ids = blocks[degree][first:first+128]
                overlap = np.array([[(m & support[i]).bit_count() for i in ids] for m in probes],
                                   dtype=int).reshape(len(probes),len(ids))
                p += (weights[overlap] @ sii[ids].reshape(len(ids),-1)).reshape(p.shape)
        result[order] = p.copy()
        cumulative[order] = monotonic()-start
        previous = order
    return result,transform_seconds,cumulative


def readouts(support, coefficients, probe_masks, dimension, orders=None):
    """Return canonical, uniform-L2 and k-SII predictions and surrogate Sobol scores.

    The canonical coefficient of S multiplies the product of its 0/1 selectors.
    For the orthogonal projection (independent fair selectors), the coefficient
    of the centered product on T is b_T = sum_{S >= T} a_S / 2**|S|.
    Summing squared b_T over output coordinates gives the trace variance.
    First/total indices and variance are per recipient; groups have no indices
    when the fitted function's variance for that recipient is zero (NaN). The
    comparison with KernelSHAP-IQ uses k-SII of this fitted function, computed
    analytically from every retained term at every requested degree.
    """
    support = [int(s) for s in support]
    values = np.asarray(coefficients, dtype=np.float64)
    probes = [int(m) for m in probe_masks]
    if (not support or support[0] != 0 or len(set(support)) != len(support)
            or values.ndim != 3 or len(values) != len(support) or dimension < 1
            or any(m < 0 or m.bit_length() > dimension for m in support + probes)):
        raise ValueError('Invalid support, coefficient tensor or selectors')
    orders = _orders(support, orders, dimension)
    tick = monotonic()
    index = {s: i for i, s in enumerate(support)}
    walsh = np.zeros_like(values)
    for s, value in zip(support, values):
        share = np.ldexp(value, -s.bit_count())
        for lower in submasks(s):
            if lower not in index:
                raise ValueError('Lattice support must contain all lower subsets')
            walsh[index[lower]] += share
    transformed = monotonic()
    energies = np.square(walsh).sum(axis=-1)
    first = np.zeros((values.shape[1], dimension))
    total = np.zeros_like(first)
    variance = energies[1:].sum(axis=0)
    for mask, energy in zip(support[1:], energies[1:]):
        if mask.bit_count() == 1:
            first[:, mask.bit_length()-1] = energy
        work = mask
        while work:
            low = work & -work
            total[:, low.bit_length()-1] += energy
            work ^= low
    for scores in (first, total):
        np.divide(scores, variance[:, None], out=scores, where=variance[:, None] > 0)
        scores[variance == 0] = np.nan
    sensitivity_seconds = monotonic()-transformed
    canonical_times, projected_times = {}, {}
    canonical = _predictions(support, values, probes, orders, cumulative_seconds=canonical_times)
    projected = _predictions(support, walsh, probes, orders, walsh=True,
                             cumulative_seconds=projected_times)
    ksii,sii_seconds,ksii_times = _ksii(support, values, index, probes, orders)
    return dict(canonical=canonical, projected=projected, ksii=ksii, sobol_first=first, sobol_total=total,
                selector_variance=variance, timings=dict(walsh_transform_seconds=transformed-tick,
                    sensitivity_seconds=sensitivity_seconds, canonical_cumulative_seconds=canonical_times,
                    projected_cumulative_seconds=projected_times, sii_transform_seconds=sii_seconds,
                    ksii_cumulative_seconds=ksii_times))


def fit_lattice(anchors, recipients, groups, evaluate, probe_masks, *, epsilon=.05,
                reference_cutoff=True, batch_size=16, deadline=None, counters=None,
                on_checkpoint=None, include_coefficients=False, return_predictions=True,
                recipient_donors=None, monitor_epsilons=()):
    """Run the original unrestricted search and maintain a predictor at paid blocks.

    evaluate must map integer model input rows to a fixed finite vector; preferably
    use one shared cold FairRowOracle. deadline is the study's absolute monotonic
    deadline; there are no per-order, node or model-input caps. counters() optionally
    returns cumulative physical cost since starting the fit. After every paid block,
    on_checkpoint(new_masks, new_coefficients, event) can persist the new terms.
    A deadline returns the last paid support even if initialization was incomplete.

    Returns ({order: predictions}, info). When requested, pop info['coefficients']
    (a [term, recipient, output] array in info['support'] order) before writing
    info as JSON. Projected order curves and sensitivity indices are computed by
    readouts(). Use return_predictions=False if readouts will already decode the
    canonical predictions. Natural frontier exhaustion is distinct from epsilon convergence.
    recipient_donors optionally supplies the fixed background for extracting the
    recipient coefficients. It does not participate in the anchor-bank search.
    monitor_epsilons records the first normal search boundary at each tolerance.
    """
    a, x, groups = _validated(anchors, recipients, groups)
    d, n = len(groups), len(a)
    probes = [int(m) for m in probe_masks]
    tolerances = sorted(set(float(v) for v in monitor_epsilons))
    if (not isfinite(epsilon) or epsilon < 0 or batch_size < 1 or
            any(not isfinite(v) or v < epsilon for v in tolerances) or
            any(m < 0 or m.bit_length() > d for m in probes)):
        raise ValueError('Invalid epsilon, monitoring tolerance, batch size or probe mask')
    started = monotonic()
    callback_seconds = 0.
    def elapsed():
        return monotonic() - started - callback_seconds
    def check():
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError('global study deadline')
    # The physical evaluator owns the cross-search-and-recipient response cache.
    cache = _SharedPointCache(evaluate) if isinstance(evaluate, FairRowOracle) else _PointCache(0)
    oracle = _Oracle(evaluate, cache, batch_size, None, None, None, check)
    if recipient_donors is None:
        donors = a
    else:
        donors, _, _ = _validated(recipient_donors, x, groups)
    game = FairDonorGame(donors, x, groups, evaluate)
    full = (1 << d)-1
    anchor_terms, coefficients, milestones = {}, {}, {}
    candidates, frontier, paid_blocks, visits = Counter(), [], [], []
    truth = variance = mse = paid_mse = None
    threshold_stops = {}
    computed = expanded = 0

    def buy(masks, prefix_mses):
        nonlocal callback_seconds, paid_mse
        # The whole block has been retained. Pool only required recipient queries.
        for first in range(0, len(masks), 8):
            check()
            block = masks[first:first+8]
            conditional = game(bits(block, d))
            if conditional.shape != (len(block), len(x), truth.shape[1]) or not np.isfinite(conditional).all():
                raise ValueError('Recipient game returned an inconsistent or nonfinite response')
            for mask, value in zip(block, conditional):
                for sub in submasks(mask, proper=True):
                    value -= coefficients[sub]
                coefficients[mask] = value
            stamp = elapsed()
            for degree in {s.bit_count() for s in block}:
                mark = milestones[degree]
                mark.setdefault('first_paid_seconds', stamp)
                mark['last_paid_seconds'] = stamp
            # Search may have evaluated a larger sibling block. Only this prefix
            # has both anchor and recipient coefficients at this checkpoint.
            paid_mse = prefix_mses[first+len(block)-1]
            event = dict(paid_count=len(coefficients), elapsed_seconds=stamp,
                         anchor_mse=paid_mse, anchor_variance=variance,
                         computed_nodes=computed, expanded_nodes=expanded)
            if counters is not None:
                event['cost'] = dict(counters())
            paid_blocks.append(event)
            if on_checkpoint is not None:
                tick = monotonic()
                on_checkpoint(list(block), conditional, dict(event))
                callback_seconds += monotonic()-tick

    def add_block(masks, mandatory=False):
        nonlocal computed, mse
        # The bounded chunk controls temporary layout memory, not search depth or coverage.
        per_node = n*n*(3*a[0].nbytes + truth[0].nbytes + 16*n + 160)
        chunk = max(1, (8 << 20)//per_node)
        for start in range(0, len(masks), chunk):
            check()
            batch = masks[start:start+chunk]
            for order in {s.bit_count() for s in batch}:
                milestones.setdefault(order, dict(order=order, first_explored_seconds=elapsed()))
            layouts = {m: _hybrid_layout(oracle, a, a, _group_columns(m, groups), True)
                       for m in batch if m != full}
            pooled = oracle.pooled_values(layouts.values())
            retained, prefix_mses = [], []
            for mask in batch:
                check()
                if mask == full:
                    row = truth.copy()
                    col = np.broadcast_to(truth.mean(axis=0), truth.shape).copy()
                else:
                    _, keys, row_counts, col_counts = layouts[mask]
                    outputs = np.stack([pooled[key] for key in keys])
                    row = _counted_mean(outputs, row_counts, n)
                    col = _counted_mean(outputs, col_counts, n)
                for sub in submasks(mask, proper=True):
                    old_row, old_col = anchor_terms[sub]
                    row -= old_row
                    col -= old_col
                computed += 1
                order = mask.bit_count()
                energy = _energy(row)
                keep = mandatory or not reference_cutoff or energy > 1e-8 * variance
                potential = None
                if keep:
                    potential = _energy(row - col if order % 2 == 0 else row + col)
                    heappush(frontier, (-potential, order, mask))
                    anchor_terms[mask] = row, col
                    prediction[:] += row
                    retained.append(mask)
                mse = _energy(truth-prediction)
                if keep:
                    prefix_mses.append(mse)
                milestones[order].setdefault('first_computed_seconds', elapsed())
                visits.append(dict(mask=mask, retained=keep, energy=energy,
                                   potential=potential, anchor_mse=mse))
            buy(retained, prefix_mses)

    def check_thresholds():
        # A fresh run at a looser epsilon only stops after initialization or a
        # complete parent expansion, even if a partial block crossed it sooner.
        for tolerance in tolerances:
            if tolerance not in threshold_stops and mse <= tolerance*variance:
                threshold_stops[tolerance] = dict(
                    paid_count=len(coefficients), elapsed_seconds=elapsed(),
                    anchor_mse=paid_mse, anchor_variance=variance, computed_nodes=computed,
                    expanded_nodes=expanded, cost=dict(counters()) if counters else {})

    reason = None
    try:
        check()
        truth = oracle.values(a)
        oracle.pin(a, truth)
        variance = _variance(truth)
        baseline = np.broadcast_to(truth.mean(axis=0), truth.shape)
        prediction = baseline.copy()
        anchor_terms[0] = (baseline, truth)
        computed = 1
        mse = _energy(truth-prediction)
        milestones[0] = dict(order=0, first_explored_seconds=0., first_computed_seconds=elapsed())
        buy([0], [mse])
        add_block([1 << i for i in range(d)], mandatory=True)
        check_thresholds()
        while frontier and mse > epsilon*variance:
            check()
            _, _, parent = heappop(frontier)
            expanded += 1
            eligible = []
            for i in range(d):
                child = parent | (1 << i)
                if child != parent:
                    candidates[child] += 1
                    if candidates[child] == child.bit_count():
                        eligible.append(child)
            add_block(eligible)
            if eligible:
                check_thresholds()
        status = 'epsilon' if mse <= epsilon*variance else 'frontier_exhausted'
    except (TimeoutError, FitExpired) as error:
        status, reason = 'deadline', str(error)
    except FitLimit as error:
        status, reason = 'query_budget', str(error)
    except BudgetStop as error:
        status, reason = error.status, str(error)

    fit_seconds = elapsed()
    support = list(coefficients)
    maximum = max((s.bit_count() for s in support), default=0)
    info = dict(status=status, reason=reason, converged=status=='epsilon', epsilon=epsilon,
                reference_cutoff=reference_cutoff, support=support, paid_terms=max(0,len(support)-1),
                max_order=maximum, complete_singletons=all((1 << i) in coefficients for i in range(d)),
                anchor_variance=variance, anchor_mse=paid_mse, search_anchor_mse=mse,
                computed_nodes=computed, threshold_stops=threshold_stops,
                anchor_retained_nodes=len(anchor_terms), expanded_nodes=expanded,
                first_order_timing_definition='first explored is before the first eligible block is evaluated',
                milestones=list(milestones.values()), paid_blocks=paid_blocks, visits=visits,
                fit_seconds=fit_seconds, checkpoint_io_seconds=callback_seconds)
    predicted = {}
    if coefficients and (include_coefficients or return_predictions):
        values = np.stack(list(coefficients.values()))
        if return_predictions:
            predicted = _predictions(support, values, probes, _orders(support,None,d))
        if include_coefficients:
            info['coefficients'] = values
    info['prediction_seconds'] = elapsed()-fit_seconds
    info['total_seconds'] = elapsed()
    return predicted, info
