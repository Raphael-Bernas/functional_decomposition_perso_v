"""Reconstruct the full top-k-plus-other vector on a sparse Boolean game.

Masks in the public interface are Python integers. The game accepts Boolean rows
and returns (coalition, recipient, channel). Only exact, admitted references
enumerate all coalitions. A model-call limit can be enforced by the caller's
shared oracle, including calls inside the lattice discovery callback.
"""
from importlib.metadata import version
from math import comb, prod
import random
from time import perf_counter

import numpy as np

from compare_shap import SHAPIQ_VERSION, InvalidEstimate, UnidentifiableDesign, fit_shapiq, _values
from compare_shap_sampled import coalition_ids, fit_sampled_ksii
from compare_sobol import sobol_coefficients, sobol_predict
from lattice import submasks

METHODS = ('lattice', 'spex', 'shapiq_mc', 'shapiq_kernel', 'shapiq_svarm',
           'shapiq_fsii_sampled', 'shapiq_ksii', 'shapiq_fsii', 'sobol')
EXACT = ('sobol', 'shapiq_ksii', 'shapiq_fsii')


def coalition_budget(d, base=1024, large=2048):
    """Same requested design allowance for every method at one post-grouping dimension."""
    if d < 1 or min(base, large) < 2:
        raise ValueError('Positive group count and coalition allowances >=2 are required')
    return large if d >= 64 else base


def selector_bits(masks, d):
    width = (d + 7) // 8
    encoded = b''.join(int(mask).to_bytes(width, 'little') for mask in masks)
    packed = np.frombuffer(encoded, dtype=np.uint8).reshape(-1, width)
    bits = np.unpackbits(packed, axis=1, bitorder='little')
    if bits[:, d:].any():
        raise ValueError('Selector exceeds feature count')
    return bits[:, :d].astype(bool, copy=False)


def _members(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


def _explanation(support, focus, d):
    terms = []
    scores = np.zeros(d)
    baseline = 0.
    for mask, value in zip(support, focus, strict=True):
        if not mask:
            baseline = float(value)
        elif value:
            group = list(_members(int(mask)))
            terms.append(dict(groups=group, value=float(value)))
            scores[group] += abs(value) / len(group)
    return dict(local_baseline=baseline, local_terms=terms, group_scores=scores.tolist())


def _term_counts(support, order):
    counts = [0] * order
    for mask in support:
        if mask:
            counts[int(mask).bit_count()-1] += 1
    return counts


def _decode(support, values, probes):
    # Work in blocks so even a long list of probe/term pairs is bounded.
    flat = np.asarray(values).reshape(len(support), -1)
    predicted = np.zeros((len(probes), flat.shape[1]))
    for first in range(0, len(support), 256):
        block = support[first:first + 256]
        included = np.array([[(int(s) & mask) == int(s) for s in block] for mask in probes],
                            dtype=float).reshape(len(probes), len(block))
        predicted += included @ flat[first:first+len(block)]
    return predicted.reshape((len(probes),) + values.shape[1:])


def _admission(method, d, order, budget, memory, shape, exact_limit):
    cube = 1 << d
    if method in EXACT:
        if d > exact_limit or cube > budget:
            return 'exact_grid_limit', f'{cube} coalitions required with exact dimension limit {exact_limit} and budget {budget}'
        estimate = cube * 8 * (prod(shape) * 6 + d)
    elif method == 'lattice':
        estimate = (d+1) * (prod(shape) * 8 + 200)
    elif method == 'spex':
        # The transform grids contain duplicates and all decoded output columns.
        estimate = budget * (prod(shape) * 64 + d * 32)
    else:
        columns = sum(comb(d, j) for j in range(order+1))
        sampled = min(cube, budget)
        estimate = 8 * (sampled*(prod(shape)*3 + 3*columns + d) + columns*(prod(shape)*4+64))
        if method in ('shapiq_fsii_sampled', 'shapiq_kernel'):
            size = columns if method == 'shapiq_fsii_sampled' else max(comb(d, j) for j in range(1, order+1))
            if sampled < size:
                return 'rank_budget', f'{sampled} coalition rows for a stage with {size} columns'
            estimate += 32 * size**2
    if estimate > memory:
        return 'memory_limit', f'estimated workspace {estimate} bytes exceeds {memory}'
    return None


def _spex(game, probes, d, order, budget, shape, seed, memory, check):
    """Pinned SPEX/FSII, one shared query design and a genuine sparse decode per RHS."""
    import shapiq
    from scipy.fft import fftn
    from shapiq.approximator.sparse.base import (
        SubsampledSignalFourier, fourier_to_moebius, sparse_fourier_transform,
    )

    start = perf_counter()
    model_time = predict_time = 0.
    rng, py_rng = np.random.get_state(), random.getstate()
    try:
        # sparse-transform generates its design using global numpy.random.
        np.random.seed(seed)
        random.seed(seed)
        est = shapiq.SPEX(n=d, max_order=order, degree_parameter=order, index='FSII', random_state=seed)
        try:
            used = int(est._set_transform_budget(budget))
        except ValueError as exc:
            if 'Insufficient budget' not in str(exc):
                raise
            raise UnidentifiableDesign(str(exc)) from exc

        # Use the upstream design, q-ary digit convention and subsampling layout.
        # All scalar decoders below see the same queries and the same peeling order.
        signal = SubsampledSignalFourier(func=lambda bits: np.zeros(len(bits)),
                                         n=d, q=2, query_args=est.query_args)
        b = signal.b
        design = np.concatenate([np.concatenate(block) for block in signal.all_queries]).astype(bool)
        unique, inverse = np.unique(design, axis=0, return_inverse=True)
        started = perf_counter()
        values = game(unique).reshape(len(unique), -1)
        model_time += perf_counter() - started
        rows = values[inverse.ravel()]
        transforms, blocks = [], []
        offset = 0
        for layout in signal.all_samples:
            delays, width = layout.shape
            block = rows[offset:offset+delays*width].reshape(delays, *([2]*b), -1)
            blocks.append(block.reshape(delays, width, -1))
            # Upstream gwht uses the same SciPy FFT and normalization per delay.
            transforms.append((fftn(block.astype(np.complex128), axes=tuple(range(1, b+1)))
                               / width).reshape(delays, width, -1))
            offset += delays*width
        if offset != len(rows):
            raise RuntimeError('Unexpected sparse-transform query layout')
        decode_rng, decode_py_rng = np.random.get_state(), random.getstate()
        predicted = np.zeros((len(probes), prod(shape)))
        support_union = set()
        largest = 0
        counts = []
        focus = None
        for channel in range(prod(shape)):
            check()
            np.random.set_state(decode_rng)
            random.setstate(decode_py_rng)
            signal.all_samples = [v[:, :, channel] for v in blocks]
            index = 0
            for stage in signal.Us:
                for repeat in stage:
                    repeat[b] = transforms[index][:, :, channel]
                    index += 1
            spectrum = {tuple(np.flatnonzero(key)): float(np.real(v)) for key, v in
                        sparse_fourier_transform(signal, **est.decoder_args).items()}
            largest = max(largest, max(map(len, spectrum), default=0))
            # A soft decoder can return terms above its nominal degree; the
            # upstream Fourier -> Möbius conversion expands all their subsets.
            if sum(1 << len(s) for s in spectrum) * 192 > memory:
                raise MemoryError('Recovered Fourier support exceeds the conversion workspace limit')
            coeff = est._process_moebius(fourier_to_moebius(spectrum) or {(): 0.})
            support = [sum(1 << int(i) for i in s) for s in est.interaction_lookup]
            if not np.isfinite(coeff).all():
                raise InvalidEstimate('Non-finite sparse decoder output')
            support_union.update(s for s, v in zip(support, coeff, strict=True) if s and v)
            counts.append(np.count_nonzero([v for s, v in zip(support, coeff, strict=True) if s]))
            if channel == 0:
                focus = _explanation(support, coeff, d)
            decoding = perf_counter()
            predicted[:, channel] = _decode(support, coeff, probes)
            predict_time += perf_counter()-decoding
        if not np.isfinite(predicted).all():
            raise InvalidEstimate('Non-finite sparse prediction')
        elapsed = perf_counter()-start
        return predicted.reshape((len(probes),)+shape), dict(
            backend='shapiq.SPEX/FSII shared Fourier design', status='ok', **focus,
            requested_degree=order, effective_degree=int(est.degree_parameter),
            max_recovered_fourier_order=largest, terms_count=len(support_union),
            terms_by_order=_term_counts(support_union, order),
            nonzero_terms_union=len(support_union),
            mean_nonzero_terms_per_output=float(np.mean(counts)), raw_transform_queries=len(design),
            transform_budget=used, coalitions_requested=len(unique), game_seconds=model_time,
            sampled_masks=coalition_ids(unique), fit_seconds=elapsed-predict_time,
            predict_seconds=predict_time, runtime_seconds=elapsed)
    finally:
        np.random.set_state(rng)
        random.setstate(py_rng)


def fit(method, order, d, game, search, probe_masks, *, seed=0, budget=None,
        memory_bytes=512*1024**2, output_shape=(5,129), exact_limit=8, check=lambda: None):
    """Return (predictions, JSON metadata). Infeasible fits return (None, metadata).

    Include endpoints explicitly in probe_masks if they should be scored.
    budget bounds design coalitions for Shapley and exact methods; SPEX's budget
    counts transform rows before duplicates. The lattice search limits and
    physical model-row limits belong to the supplied search and game oracles.
    """
    budget = coalition_budget(d) if budget is None else budget
    shape = tuple(output_shape)
    if method not in METHODS or not (1 <= order <= min(5, d)) or budget < 2:
        raise ValueError('Unknown method or invalid order / budget')
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError('output_shape must be (recipients, channels)')
    probes = [int(m) for m in probe_masks]
    if any(m < 0 or m.bit_length() > d for m in probes):
        raise ValueError('Probe mask exceeds group count')
    refusal = _admission(method, d, order, budget, memory_bytes, shape, exact_limit)
    if refusal:
        return None, dict(status=refusal[0], reason=refusal[1], runtime_seconds=0.)

    def checked(bits):
        check()
        output = np.asarray(game(bits), dtype=np.float64)
        if output.shape != (len(bits),)+shape or not np.isfinite(output).all():
            raise ValueError(f'Game returned shape {output.shape} or nonfinite values, expected {(len(bits),)+shape}')
        return output

    if method != 'lattice' and method != 'sobol':
        if version('shapiq') != SHAPIQ_VERSION:
            raise RuntimeError(f'Requires validated shapiq=={SHAPIQ_VERSION}')
        import shapiq  # Exclude first-import time from timing each solver.
    start = perf_counter()
    info = {}
    try:
        if method == 'spex':
            return _spex(checked, probes, d, order, budget, shape, int(seed) % 2**32, memory_bytes, check)
        if method == 'lattice':
            res = search(order)
            support = sorted(map(int, res['support']), key=lambda m: (m.bit_count(), m))
            info = {name:res[name] for name in ('computed_nodes','expanded_nodes','search_seconds') if name in res}
            # The search reconstructs outputs of the anchor sentences. The separate
            # fit/fresh scores below measure donor-averaged coalition predictions.
            eligible = sum(comb(d, j) for j in range(1, order + 1))
            variance, mse = res.get('anchor_variance'), res.get('anchor_mse')
            info.update(backend='potential-lattice', search_status=res['status'],
                        search_converged=res.get('converged', res['status'] == 'epsilon'),
                        search_epsilon=res.get('epsilon'), search_energy_cutoff=res.get('reference_cutoff'),
                        search_anchor_variance=variance, search_anchor_mse=mse,
                        search_anchor_r2=1 - mse / variance if variance and mse is not None else None,
                        eligible_terms=eligible, retained_fraction=sum(bool(m) for m in support) / eligible)
            if 'computed_nodes' in res:
                # The original computed-node counter includes the empty baseline.
                searched = max(0, res['computed_nodes'] - 1)
                info.update(searched_terms=searched, search_fraction=searched / eligible)
            if res['status'] not in ('epsilon','exhaustive','order_limit','frontier_exhausted'):
                return None, dict(info, status=res['status'], reason=res.get('reason'),
                                  partial_terms=max(0,len(support)-1), runtime_seconds=perf_counter()-start)
            if len(support) * (16 * prod(shape) + 200) > memory_bytes:
                raise MemoryError('Discovered support exceeds coefficient workspace limit')
            if not support or support[0] != 0:
                return None, dict(info, status=res['status'], reason=res.get('reason'),
                                  runtime_seconds=perf_counter()-start)
            values = checked(selector_bits(support, d)).copy()
            lut = {mask:i for i, mask in enumerate(support)}
            for i, mask in enumerate(support):
                for sub in submasks(mask, proper=True):
                    values[i] -= values[lut[sub]]
            info['coalitions_requested'] = len(support)
        elif method == 'sobol':
            cube = 1 << d
            table = checked(selector_bits(range(cube), d))
            stamp = perf_counter()
            coefficients = sobol_coefficients(table)
            transform = perf_counter()
            support = [m for m in range(cube) if m.bit_count() <= order]
            values = coefficients[support]
            info.update(backend='exact Boolean Sobol-ANOVA', coalitions_requested=cube,
                        full_table_seconds=stamp-start, transform_seconds=transform-stamp)
        else:
            sampled = min(budget, 1 << d)
            if method == 'shapiq_mc':
                support, values, backend = fit_sampled_ksii(method, checked, d, order, sampled, seed, shapiq, _values)
            else:
                index = 'shapiq_fsii' if method == 'shapiq_fsii_sampled' else method
                if method == 'shapiq_fsii_sampled' and sampled == 1 << d:
                    # Use the actual regression even if the finite game is exhausted.
                    from compare_shap import _sample_fsii
                    support, values, backend = _sample_fsii(checked, d, order, sampled, seed, shapiq)
                else:
                    allowance = None if method in EXACT else sampled
                    support, values, backend = fit_shapiq(index, d, order, checked, budget=allowance, seed=seed)
            info = dict(backend)
            info['coalitions_requested'] = backend['coalitions']
        fitted = perf_counter()
        if method == 'sobol':
            predicted = sobol_predict(coefficients, np.array(probes, dtype=np.int64), order)
            info['truncation_seconds'] = perf_counter()-transform
        else:
            predicted = _decode(support, values, probes)
        finished = perf_counter()
        if not np.isfinite(predicted).all() or not np.isfinite(values).all():
            raise InvalidEstimate('Solver produced nonfinite coefficients or predictions')
        nonempty = np.asarray(support) != 0
        nonzero = values[nonempty].reshape(int(nonempty.sum()), prod(shape)) != 0
        info.update(_explanation(support, values[:,0,0], d), status='ok', terms_count=len(support)-1,
                    terms_by_order=_term_counts(support,order), nonzero_terms_union=int(nonzero.any(axis=1).sum()),
                    mean_nonzero_terms_per_output=float(nonzero.sum(axis=0).mean()),
                    fit_seconds=fitted-start, predict_seconds=finished-fitted, runtime_seconds=finished-start)
        return predicted, info
    except (UnidentifiableDesign, MemoryError) as exc:
        status = 'memory_limit' if isinstance(exc, MemoryError) else 'insufficient_budget_or_rank'
        return None, dict(info, status=status, reason=str(exc), runtime_seconds=perf_counter()-start)
    except (InvalidEstimate, np.linalg.LinAlgError) as exc:
        return None, dict(info, status='numeric_limit', reason=str(exc), runtime_seconds=perf_counter()-start)


def warmup(long=True):
    """Load pinned backends and compile representative sparse decoders outside fit timers."""
    start = perf_counter()
    from numba import set_num_threads
    set_num_threads(1)
    import shapiq
    if version('shapiq') != SHAPIQ_VERSION:
        raise RuntimeError(f'Requires validated shapiq=={SHAPIQ_VERSION}')
    imported = perf_counter()
    runs = []
    def synthetic(x):
        a,b = x[:,0].astype(float),x[:,-1].astype(float)
        return (.36 + .23*a - .11*b + .21*a*b)[:,None,None]
    for d, r in ([(8,2),(128,5)] if long else [(8,2)]):
        probes = [0, (1<<d)-1]
        pred, entry = fit('spex',r,d,synthetic,None,probes,seed=433,budget=2048,output_shape=(1,1))
        if pred is None or not np.isfinite(pred).all():
            raise RuntimeError(f'SPEX failed to initialize at d={d}, order {r}: {entry}')
        runs.append(dict(d=d, order=r, seconds=entry['runtime_seconds'], degree=entry['effective_degree']))
    return dict(import_seconds=imported-start, seconds=perf_counter()-start, numba_threads=1,
                sparse_transform=version('sparse-transform'), shapiq=version('shapiq'), fits=runs)
