"""Fair standalone and all-orders KernelSHAP-IQ timings on one recipient/donor game."""
from importlib.metadata import version
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np

from compare_shap import fit_shapiq, SHAPIQ_VERSION, UnidentifiableDesign, InvalidEstimate
from compare_shap_sampled import coalition_ids
from scaling_methods import _decode


class KernelRankDeficient(UnidentifiableDesign):
    """The selected maximum-order design cannot identify a required WLS stage."""
    def __init__(self, degree, rank, columns, budget):
        self.unidentifiable_order = degree
        self.rank = rank
        self.required_rank = columns
        self.budget = budget
        super().__init__(f'KernelSHAP-IQ degree {degree} sampled design has rank {rank}'
                         f' for {columns} columns at {budget} coalitions')


def sampled_kernel(game, d, order, probe_masks, seed, budget):
    """Cold-call the pinned vector-output estimator using its actual sampled coalitions."""
    start = perf_counter()
    support, values, info = fit_shapiq(
        'shapiq_kernel', d, order, game, budget=min(1 << d, budget), seed=seed)
    prediction = _decode(support, values, probe_masks)
    return prediction, dict(info, solver_and_game_seconds=perf_counter()-start)


def _shared_orders(game, probes, seed, d, budget):
    """One sequence of upstream SII regression stages and one k-SII readout per degree."""
    import shapiq
    from scipy.special import bernoulli

    started = perf_counter()
    size = 1 << d
    estimator = shapiq.KernelSHAPIQ(n=d, max_order=d, index='k-SII', random_state=seed)
    sampler = estimator._sampler
    sampler.sample(budget)
    bits = sampler.coalitions_matrix
    masks = np.asarray(coalition_ids(bits), dtype=int)
    if len(set(masks)) != len(masks) or (budget==size and len(masks)!=size):
        raise ValueError('Kernel returned an invalid unique coalition design')
    cardinality = np.asarray([i.bit_count() for i in range(size)])
    mask_sizes = cardinality[masks]
    coefficient_weights = estimator._get_regression_coefficient_weights(d, 'SII')
    bernoulli_weights = np.ravel(bernoulli(d))
    stages = []
    for degree in range(1, d+1):
        terms = np.fromiter((sum(1 << j for j in term) for term in combinations(range(d),degree)),
                            dtype=int)
        intersections = cardinality[masks[:,None] & terms]
        design = coefficient_weights[degree,intersections]
        # The complete design is full rank wherever a regression is needed.
        # Apply the same pre-inference rank check as the pinned sampled comparator.
        if budget < size and (degree <= 2 or 2*degree <= d):
            rank = int(np.linalg.matrix_rank(design))
            if rank < len(terms):
                raise KernelRankDeficient(degree,rank,len(terms),budget)
        stages.append((terms,intersections,design))
    responses = np.asarray(game(bits),dtype=float)
    if len(responses)!=len(masks) or not np.isfinite(responses).all():
        raise ValueError('Kernel received invalid model responses')
    shape = responses.shape[1:]
    flat = responses.reshape(len(masks),-1)
    baseline = flat[sampler.empty_coalition_index]
    residual = flat - baseline
    prediction = np.broadcast_to(baseline, (len(probes),flat.shape[1])).copy()
    outputs = {}
    for degree, (terms, intersections, design) in enumerate(stages, start=1):
        this_sii = np.zeros((len(terms),flat.shape[1]))
        interior = (mask_sizes >= degree) & (mask_sizes <= d-degree)
        border = ~interior
        if degree > 2:
            # The reference visits every boundary (coalition, interaction) pair in Python.
            # Its weights depend only on coalition size, order and intersection size.
            kernel = np.zeros((d+1,degree+1))
            for s in np.unique(mask_sizes[border]):
                for h in range(max(0, s+degree-d), min(s,degree)+1):
                    kernel[s,h] = estimator._ground_truth_sii_weight(s,degree,h)
            edge_weights = kernel[mask_sizes[border,None],intersections[border]]
            this_sii = edge_weights.T @ residual[border]
        if degree <= 2 or np.any(interior):
            weight = estimator._init_kernel_weights(degree)[mask_sizes] * sampler.sampling_adjustment_weights
            target = residual if degree <= 2 else np.where(interior[:,None],residual,0.)
            weighted_design = weight[:,None]*design
            try:
                this_sii += np.linalg.solve(design.T @ weighted_design, weighted_design.T @ target)
            except np.linalg.LinAlgError:
                root = np.sqrt(weight)[:,None]
                this_sii += np.linalg.lstsq(root*design,root*target,rcond=None)[0]
        residual -= design @ this_sii
        # A degree-r SII coefficient contributes B_{r-j} to each j-element subset,
        # excluding the empty set. A probe restores exactly C(h,j) such subsets,
        # where h is its intersection with the interaction. This incremental sum
        # gives the official k-SII subset-sum decoder for every k.
        multipliers = np.array([sum(comb(h,j)*bernoulli_weights[degree-j] for j in range(1,h+1))
                                for h in range(degree+1)])
        prediction += multipliers[cardinality[probes[:,None] & terms]] @ this_sii
        outputs[degree] = dict(prediction=prediction.reshape((len(probes),)+shape).copy(),
                               shared_prefix_seconds=perf_counter()-started)
    return outputs, perf_counter()-started, masks, responses


def kernel_orders(table, probe_masks, seed, *, strict=True):
    """Fit every admissible order, both independently and progressively.

    The caller pays for its complete cube of real model predictions separately.
    Standalone seconds time the real pinned vector-output fits, including decoding.
    Shared prefix time is from the start of one progressive run through that degree.
    Both paths see identical model responses; their scoring masks are arbitrary.
    """
    import shapiq  # Exclude first import, just as in the scaling warmup.
    if version('shapiq') != SHAPIQ_VERSION:
        raise RuntimeError(f'Requires validated shapiq=={SHAPIQ_VERSION}')
    table = np.asarray(table, dtype=np.float64)
    size = len(table)
    d = size.bit_length()-1
    if not 1 <= d <= 10 or size != 1 << d or table.ndim < 2 or not np.isfinite(table).all():
        raise ValueError('Expected a finite complete table for one through ten features')
    probes = np.asarray(probe_masks,dtype=int)
    if probes.ndim!=1 or not len(probes) or np.any((probes<0) | (probes>=size)):
        raise ValueError('Invalid prediction masks')
    def game(bits):
        return table[np.asarray(coalition_ids(bits))]
    outputs,elapsed,_,_ = _shared_orders(game,probes,seed,d,size)
    for degree, result in outputs.items():
        began = perf_counter()
        standalone, info = sampled_kernel(game,d,degree,probes,seed,size)
        result['standalone_seconds'] = perf_counter()-began
        result['max_abs_difference'] = float(np.max(np.abs(result['prediction']-standalone)))
        # The pinned solver uses 1e8 boundary weights in its normal equations.
        # Different BLAS reduction orders in equivalent multiple-RHS solves can
        # move probability outputs by a few 1e-8. Never silently accept a failed check.
        result['shared_verified'] = bool(np.allclose(result['prediction'], standalone, rtol=1e-6, atol=5e-7))
        if strict and not result['shared_verified']:
            raise ValueError(f'Kernel solvers disagree at order {degree}, max difference '
                             f'{result["max_abs_difference"]:.3g}')
        result['standalone_prediction'] = standalone
        result['standalone_backend'] = info['backend']
    return dict(by_order=outputs, shared_seconds=elapsed, max_order=d, table_rows=size,
                backend='shapiq.KernelSHAPIQ complete design, shared SII stages and k-SII readouts')


def progressive_sampled_kernel(game, d, probe_masks, seed, budget):
    """All k-SII readouts on the *same* pinned maximum-order sampled design.

    These lower-order fits share a sample chosen for order d. Dedicated fits use
    their native order-specific designs. Wall timing ends before a verification
    replay that uses stored responses only and incurs zero additional model rows.
    """
    import shapiq
    if version('shapiq') != SHAPIQ_VERSION:
        raise RuntimeError(f'Requires validated shapiq=={SHAPIQ_VERSION}')
    if not 1 <= d <= 10 or not 2 <= budget <= 1<<d:
        raise ValueError('Invalid sampled dimension or allowance')
    probes = np.asarray(probe_masks,dtype=int)
    if probes.ndim!=1 or not len(probes) or np.any((probes<0) | (probes>=1<<d)):
        raise ValueError('Invalid prediction masks')
    outputs,elapsed,masks,values = _shared_orders(game,probes,seed,d,budget)
    verification_start = perf_counter()
    lookup = {int(mask):i for i,mask in enumerate(masks)}
    def replay(bits):
        ids = coalition_ids(bits)
        if set(ids)!=set(lookup):
            raise ValueError('Pinned replay requested different coalitions')
        return values[[lookup[m] for m in ids]]
    pinned, info = sampled_kernel(replay,d,d,probes,seed,budget)
    max_error = float(np.max(np.abs(pinned-outputs[d]['prediction'])))
    if not np.allclose(pinned,outputs[d]['prediction'],rtol=1e-6,atol=5e-7):
        raise InvalidEstimate(f'Sampled shared and official Kernel differ at maximum degree: {max_error:.3g}')
    return dict(by_order=outputs, status='ok', rank_sufficient=True, shared_seconds=elapsed,
                max_abs_difference=max_error,
                verification_seconds=perf_counter()-verification_start, max_order=d,
                coalitions=info['coalitions'], requested_budget=budget,
                backend='shapiq.KernelSHAPIQ maximum-order sampled design, shared SII stages')
