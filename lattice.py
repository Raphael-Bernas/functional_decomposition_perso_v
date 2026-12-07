"""Adaptive anchored lattice on fixed-width token rows and fixed feature groups.

Only NumPy and a batch evaluator are required. Each retained mask represents a
subset of groups. Averaging the anchored inclusion–exclusion recurrence over
donors yields the additive terms used for search and held-out reconstruction.
"""
from __future__ import annotations

import math
import mmap
import time
from collections import Counter, OrderedDict
from heapq import heappop, heappush
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class BudgetStop(RuntimeError):
    """Stop a computation at a reported resource boundary."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def submasks(mask, proper=False):
    """Enumerate all subsets of the bitset, including the empty subset."""
    if proper and mask == 0:
        return
    subset = (mask - 1) & mask if proper else mask
    while True:
        yield subset
        if subset == 0:
            break
        subset = (subset - 1) & mask


def _token_rows(rows):
    rows = np.asarray(rows)
    if rows.ndim != 2 or not all(rows.shape) or rows.dtype.kind not in "iu":
        raise ValueError("token rows must be a nonempty (rows, positions) integer array")
    return np.ascontiguousarray(rows, dtype=np.int64)


def _energy(values):
    return float(np.square(values).sum(dtype=np.float64) / len(values))


def _variance(values):
    shifted = values - values[0]
    return _energy(shifted - shifted.mean(axis=0))


def _quality(truth, prediction, decision_indices=None):
    variance = _variance(truth)
    mse = _energy(truth - prediction)
    truth_decision = truth if decision_indices is None else truth[:, decision_indices]
    pred_decision = prediction if decision_indices is None else prediction[:, decision_indices]
    l1 = float(np.abs(truth - prediction).sum(dtype=np.float64) / len(truth))
    return dict(
        mse=mse,
        variance=variance,
        r2=1 - mse / variance if variance else None,
        mean_l1=l1,
        mean_half_l1=l1 / 2,
        decision_agreement=float(np.mean(truth_decision.argmax(axis=1) == pred_decision.argmax(axis=1))),
        max_abs_error=float(np.abs(truth - prediction).max()),
        mean_negative_mass=float(-np.minimum(prediction, 0).sum(dtype=np.float64) / len(truth)),
    )


def _project(values, indices):
    selected = values[:, indices]
    remainder = values.sum(axis=1, keepdims=True, dtype=np.float64) - selected.sum(
        axis=1, keepdims=True, dtype=np.float64)
    return np.concatenate((selected, remainder.astype(values.dtype)), axis=1)


def _evaluated_quality(truth, prediction, decisions, projection):
    scores = _quality(truth, prediction, decisions)
    if projection is not None:
        projected_truth = _project(truth, projection)
        scores["projected"] = _quality(projected_truth, _project(prediction, projection),
                                       np.arange(projection.size))
        scores["projected"]["true_top1_in_frozen_list"] = float(np.isin(truth.argmax(1), projection).mean())
        scores["projected"]["mean_other_mass"] = float(projected_truth[:, -1].mean())
    return scores


class _ComponentSpill:
    """Store retained marginals on disk beyond the resident component budget."""

    def __init__(self, directory, resident_bytes):
        self.directory = Path(directory)
        self.resident_bytes = resident_bytes
        self.scratch = None
        self.files = []
        self.stats = {phase: dict(components=0, arrays=0, bytes=0) for phase in ('search', 'holdout')}

    def store(self, phase, *values):
        if self.scratch is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.scratch = TemporaryDirectory(prefix='lattice-', dir=self.directory)
        path = Path(self.scratch.name) / f'{len(self.files)}.bin'
        size = sum(array.nbytes for array in values)
        with path.open('w+b') as stream:
            for array in values:
                array.tofile(stream)
            mapping = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_READ)
        self.files.append((path, mapping))
        result = []
        offset = 0
        for array in values:
            result.append(np.ndarray(array.shape, dtype=array.dtype, buffer=mapping, offset=offset))
            offset += array.nbytes
        summary = self.stats[phase]
        summary['components'] += 1
        summary['arrays'] += len(values)
        summary['bytes'] += size
        return tuple(result)

    def release(self):
        while self.files:
            path, mapping = self.files.pop()
            mapping.close()
            path.unlink(missing_ok=True)

    def close(self):
        try:
            self.release()
        finally:
            if self.scratch is not None:
                self.scratch.cleanup()


class _PointCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
        self.bytes = 0

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        return None

    def put(self, key, value):
        if value.nbytes > self.capacity:
            return
        if key in self.data:
            self.bytes -= self.data.pop(key).nbytes
        self.data[key] = value.copy()
        self.bytes += value.nbytes
        while self.bytes > self.capacity:
            _, evicted = self.data.popitem(last=False)
            self.bytes -= evicted.nbytes


class _Oracle:
    def __init__(self, evaluate, cache, batch_size, query_limit, phase_end, deadline, guard):
        self.evaluate, self.cache = evaluate, cache
        self.batch_size, self.query_limit = batch_size, query_limit
        self.phase_end, self.deadline, self.guard = phase_end, deadline, guard
        self.seen = set()
        self.pinned = {}
        self.requested_rows = self.evaluated_rows = self.batches = 0
        self.oracle_seconds = 0.0
        self.channels = None

    def check(self):
        now = time.monotonic()
        if self.deadline is not None and now >= self.deadline:
            raise BudgetStop("deadline", "shared monotonic deadline reached")
        if self.phase_end is not None and now >= self.phase_end:
            raise BudgetStop("time_budget", "phase time allowance reached")
        if self.guard is not None:
            self.guard()

    def prepare(self, points):
        self.check()
        self.requested_rows += len(points)
        rows, inverse = np.unique(points, axis=0, return_inverse=True)
        keys = [row.tobytes() for row in rows]
        if (self.query_limit is not None
                and len(self.seen) + sum(key not in self.seen for key in keys) > self.query_limit):
            raise BudgetStop("query_budget", "next coalition exceeds the distinct input budget")
        return rows, keys, inverse.ravel()

    def evaluate_batch(self, rows):
        self.check()
        started = time.monotonic()
        output = np.asarray(self.evaluate(rows))
        self.oracle_seconds += time.monotonic() - started
        if output.ndim == 1:
            output = output[:, None]
        if (output.ndim != 2 or output.shape[0] != len(rows) or not output.shape[1]
                or output.dtype.kind not in "fiub" or not np.isfinite(output).all()):
            raise ValueError("evaluate must return a finite array of shape (batch, channels)")
        if self.channels is not None and self.channels != output.shape[1]:
            raise ValueError("evaluate changed its output dimension")
        self.channels = output.shape[1]
        self.evaluated_rows += len(rows)
        self.batches += 1
        return output.astype(np.result_type(output.dtype, np.float32), copy=False)

    def pooled_values(self, layouts):
        """Gather cached rows first, then pack the remaining rows into full batches."""
        values, missing = {}, {}
        for rows, keys, *_ in layouts:
            for row, key in zip(rows, keys):
                if key in values or key in missing:
                    continue
                known = self.pinned[key] if key in self.pinned else self.cache.get(key)
                if known is None:
                    missing[key] = row
                else:
                    values[key] = known
        self.seen.update(values)
        keys = list(missing)
        for start in range(0, len(keys), self.batch_size):
            batch = keys[start:start+self.batch_size]
            output = self.evaluate_batch(np.stack([missing[key] for key in batch]))
            for key, value in zip(batch, output):
                values[key] = value
                if self.cache.capacity:
                    self.cache.put(key, value)
            self.seen.update(batch)
        return values

    def batches_of(self, rows, keys):
        for first in range(0, len(rows), self.batch_size):
            self.check()
            last = min(first + self.batch_size, len(rows))
            chunk = keys[first:last]
            if self.pinned or self.cache.capacity:
                values = [self.pinned[key] if key in self.pinned else self.cache.get(key) for key in chunk]
                missing = [i for i, value in enumerate(values) if value is None]
            else:
                missing = list(range(len(chunk)))
            if missing:
                output = self.evaluate_batch(rows[first:last][missing])
            if len(missing) == len(chunk):
                if self.cache.capacity:
                    for key, value in zip(chunk, output):
                        self.cache.put(key, value)
            else:
                for index, value in zip(missing, output if missing else ()):
                    values[index] = value
                    self.cache.put(chunk[index], value)
                output = np.stack(values)
            self.channels = output.shape[1]
            self.seen.update(chunk)
            yield first, output

    def values(self, points):
        rows, keys, inverse = self.prepare(points)
        return np.concatenate([v for _, v in self.batches_of(rows, keys)])[inverse]

    def pin(self, points, values):
        self.pinned.update((row.tobytes(), output) for row, output in zip(points, values))

    def counts(self):
        return dict(unique_queries=len(self.seen), evaluated_rows=self.evaluated_rows,
                    requested_rows=self.requested_rows, oracle_batches=self.batches,
                    oracle_seconds=self.oracle_seconds)


def _group_columns(mask, groups):
    return [p for g, positions in enumerate(groups) if mask & (1 << g) for p in positions]


def _weighted_add(result, counts, index, value):
    for target in np.flatnonzero(counts[index]):
        count = counts[index, target]
        result[target] += value if count == 1 else count * value


def _hybrid_layout(oracle, recipients, anchors, columns, include_columns):
    nr, na = len(recipients), len(anchors)
    hybrids = np.broadcast_to(anchors, (nr, *anchors.shape)).copy()
    hybrids[:, :, columns] = recipients[:, None, columns]
    rows, keys, inverse = oracle.prepare(hybrids.reshape(nr * na, -1))
    row_counts = np.bincount(inverse * nr + np.repeat(np.arange(nr), na),
                             minlength=len(rows) * nr).reshape(-1, nr)
    col_counts = None
    if include_columns:
        col_counts = np.bincount(inverse * na + np.tile(np.arange(na), nr),
                                 minlength=len(rows) * na).reshape(-1, na)
    return rows, keys, row_counts, col_counts


def _hybrid_means(oracle, recipients, anchors, columns, include_columns, prepared=None):
    """Average over each side, preserving the sorted accumulation order of each subset."""
    nr, na = len(recipients), len(anchors)
    if prepared is None:
        rows, keys, row_counts, col_counts = _hybrid_layout(oracle, recipients, anchors, columns, include_columns)
        batches = oracle.batches_of(rows, keys)
    else:
        (_, keys, row_counts, col_counts), pooled = prepared
        batches = ((0, [pooled[key] for key in keys]),)
    row = col = None
    for first, output in batches:
        if row is None:
            width, dtype = len(output[0]), output[0].dtype
            row = np.zeros((nr, width), dtype=dtype)
            if include_columns:
                col = np.zeros((na, width), dtype=dtype)
        for index, value in enumerate(output, start=first):
            _weighted_add(row, row_counts, index, value)
            if col is not None:
                _weighted_add(col, col_counts, index, value)
    row /= na
    if col is not None:
        col /= nr
    return row, col


def _training_component(mask, groups, anchors, truth, components, oracle, prepared=None):
    if mask == (1 << len(groups)) - 1:
        row = truth.copy()
        col = np.broadcast_to(truth.mean(axis=0), truth.shape).copy()
    else:
        row, col = _hybrid_means(oracle, anchors, anchors, _group_columns(mask, groups), True, prepared)
    for subset in submasks(mask, proper=True):
        prior_row, prior_col = components[subset]
        row -= prior_row
        col -= prior_col
    return row, col


def _heldout(oracle, points, anchors, anchor_truth, groups, support, decisions, projection, checkpoints,
             collect_details, spill):
    truth = oracle.values(points)
    oracle.pin(points, truth)
    baseline = np.broadcast_to(anchor_truth.mean(axis=0), truth.shape)
    components = {0: baseline}
    memory = baseline[0].nbytes
    prediction = baseline.copy()
    full = (1 << len(groups)) - 1
    variance = _variance(truth)

    def checkpoint(count, mask):
        mse = _energy(truth - prediction)
        checkpoints.append(dict(evaluated_nodes=count, mask=mask,
                                mse=mse, r2=1 - mse / variance if variance else None,
                                unique_queries=len(oracle.seen)))

    checkpoint(1, 0)
    for count, mask in enumerate(support[1:], start=2):
        oracle.check()
        if mask == full:
            row = truth.copy()
        else:
            row, _ = _hybrid_means(oracle, points, anchors, _group_columns(mask, groups), False)
        for subset in submasks(mask, proper=True):
            row -= components[subset]
        if spill is not None and memory + row.nbytes > spill.resident_bytes:
            components[mask], = spill.store('holdout', row)
        else:
            components[mask] = row
            memory += row.nbytes
        prediction += row
        if count == len(groups) + 1 or count == len(support) or count & (count - 1) == 0:
            checkpoint(count, mask)
    quality = _evaluated_quality(truth, prediction, decisions, projection)
    if collect_details:
        energies = {mask: _energy(row) for mask, row in components.items() if mask}
        order_components = {mask: (row,) for mask, row in components.items()}
        quality['orders'] = _order_summary(order_components, energies, truth, variance)
    return quality, truth, prediction


def _order_summary(components, energies, truth, variance):
    prediction = components[0][0].copy()
    previous_mse = _energy(truth - prediction)
    orders = sorted({mask.bit_count() for mask in energies})
    summary = []
    for order in orders:
        masks = [mask for mask in energies if mask.bit_count() == order]
        joint = np.zeros_like(prediction)
        for mask in masks:
            joint += components[mask][0]
        prediction += joint
        mse = _energy(truth - prediction)
        energy = [energies[mask] for mask in masks]
        summary.append(dict(order=order, count=len(masks), energy_sum=sum(energy),
                            energy_median=float(np.median(energy)), joint_energy=_energy(joint),
                            cumulative_r2=1 - mse / variance if variance else None,
                            incremental_r2=(previous_mse - mse) / variance if variance else None))
        previous_mse = mse
    return summary


def _native_summary(components, truth, prediction, groups, focus, collect_details):
    terms = []
    for mask, (rows, _) in components.items():
        if mask:
            values = rows[0, focus] if focus.size else rows[0]
            terms.append((float(np.square(values).sum(dtype=np.float64)), mask))
    ranked = sorted(terms, reverse=True)
    selected = ranked if collect_details else ranked[:12]
    native_terms = [dict(mask=mask, order=mask.bit_count(), columns=_group_columns(mask, groups),
                         energy=score, contribution=components[mask][0][0, focus].tolist())
                    for score, mask in selected]
    output = dict(
        focus_indices=focus.tolist(),
        truth=truth[0, focus].tolist(),
        prediction=prediction[0, focus].tolist(),
        baseline=components[0][0][0, focus].tolist(),
        strongest_terms=native_terms[:12],
    )
    if collect_details:
        output['all_terms'] = native_terms
    return output


def run_search(anchors, groups, evaluate, *, holdout=None, epsilon=.05, reference_cutoff=False,
               batch_size=32, max_queries=None, max_nodes=256, max_seconds=None, deadline=None,
               guard=None, point_cache_bytes=0, max_component_bytes=1 << 30,
               max_holdout_queries=None, holdout_fraction=.25, focus_indices=(),
               decision_indices=None, projection_indices=None, on_step=None, return_arrays=False,
               collect_details=False, exhaustive=False, spill_directory=None, max_order=None,
               batch_siblings=False, support_only=False):
    """Run the lattice using whole-bank hybrids and optional independent holdout rows.

    ``evaluate`` receives actual integer token rows and returns scalar or vector
    outputs. Search bounds count distinct input sequences and computed subsets
    (including rejected subsets), regardless of external caching. ``deadline``
    is an absolute monotonic timestamp. ``on_step`` receives progress records.
    Held-out errors exclude any re-selection of interaction support, and their
    model queries are charged separately from search queries.
    ``collect_details`` adds all native focus contributions and held-out order summaries.
    ``exhaustive`` continues past the target error until all 2**d subsets are
    retained or a resource boundary is reached. Use it with small group counts.
    ``spill_directory`` makes the component byte limit a resident threshold.
    Further retained components stay in lossless file-backed arrays until the
    end of their phase. The threshold covers retained marginals only.
    ``batch_siblings`` pools missing inputs among mandatory singletons and among
    children of a single expanded parent, preserving subset acceptance order.
    Intermediate query counters include any already issued sibling queries.
    ``support_only`` omits optional post-search diagnostics for timed fits.
    """
    if max_order is not None and (not isinstance(max_order, int) or max_order < 1 or exhaustive):
        raise ValueError("max_order must be a positive integer in a non-exhaustive search")
    anchors = _token_rows(anchors)
    holdout = _token_rows(holdout) if holdout is not None else None
    groups = tuple(tuple(group) for group in groups)
    columns = [p for group in groups for p in group]
    if (not groups or any(not group for group in groups) or len(set(columns)) != len(columns)
            or any(not isinstance(p, (int, np.integer)) or not 0 <= p < anchors.shape[1] for p in columns)):
        raise ValueError("groups must be disjoint nonempty groups of token position indices")
    fixed = sorted(set(range(anchors.shape[1])) - set(columns))
    if np.any(anchors[:, fixed] != anchors[0, fixed]) or (holdout is not None and (
            holdout.shape[1] != anchors.shape[1] or np.any(holdout[:, fixed] != anchors[0, fixed]))):
        raise ValueError("all token rows must have the same width and values at ungrouped positions")
    if not math.isfinite(epsilon) or epsilon < 0 or batch_size < 1 or not 0 <= holdout_fraction < 1:
        raise ValueError("epsilon must be finite and nonnegative, batch_size positive, holdout_fraction in [0,1)")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    if exhaustive and reference_cutoff:
        raise ValueError("exhaustive search requires reference_cutoff=False")
    if support_only and (return_arrays or collect_details or holdout is not None):
        raise ValueError("support_only is for searches without held-out or detailed outputs")

    spill = (_ComponentSpill(spill_directory, max_component_bytes)
             if spill_directory is not None and max_component_bytes is not None else None)
    try:
        return _run_search(anchors, groups, evaluate, holdout, epsilon, reference_cutoff,
                           batch_size, max_queries, max_nodes, max_seconds, deadline, guard,
                           point_cache_bytes, max_component_bytes, max_holdout_queries,
                           holdout_fraction, focus_indices, decision_indices, projection_indices,
                           on_step, return_arrays, collect_details, exhaustive, spill, max_order,
                           batch_siblings, support_only)
    finally:
        if spill is not None:
            spill.close()


def _run_search(anchors, groups, evaluate, holdout, epsilon, reference_cutoff, batch_size,
                max_queries, max_nodes, max_seconds, deadline, guard, point_cache_bytes,
                max_component_bytes, max_holdout_queries, holdout_fraction, focus_indices,
                decision_indices, projection_indices, on_step, return_arrays, collect_details,
                exhaustive, spill, max_order, batch_siblings, support_only):

    start = time.monotonic()
    end = start + max_seconds if max_seconds is not None else None
    phase_end = end - max_seconds * holdout_fraction if end is not None and holdout is not None else end
    cache = _PointCache(point_cache_bytes)
    oracle = _Oracle(evaluate, cache, batch_size, max_queries, phase_end, deadline, guard)
    components, energies, candidates, frontier = {}, {}, Counter(), []
    trace = []
    computed = expanded = memory = 0
    truth = prediction = variance = None
    initial_complete = False
    decisions = None if decision_indices is None else np.asarray(decision_indices, dtype=np.int64)
    projection = None if projection_indices is None else np.asarray(projection_indices, dtype=np.int64)
    focus = np.asarray(focus_indices, dtype=np.int64)

    def progress(mask, retained, potential=None, energy=None):
        mse = _energy(truth - prediction)
        event = dict(mask=mask, order=mask.bit_count(), retained=retained, potential=potential,
                     energy=energy, computed_nodes=computed, retained_nodes=len(components),
                     expanded_nodes=expanded, mse=mse, r2=1 - mse / variance if variance else None,
                     seconds=time.monotonic() - start, unique_queries=len(oracle.seen),
                     evaluated_rows=oracle.evaluated_rows, initialization_complete=initial_complete)
        trace.append(event)
        if on_step is not None:
            on_step(event)
        return mse

    def add(mask, mandatory=False, last_singleton=False, prepared=None):
        nonlocal computed, memory, initial_complete
        oracle.check()
        if max_nodes is not None and computed >= max_nodes:
            raise BudgetStop("node_budget", "computed subset budget reached")
        if spill is None and max_component_bytes is not None and memory + 2 * truth.nbytes > max_component_bytes:
            raise BudgetStop("memory_budget", "retained marginal workspace budget reached")
        row, col = _training_component(mask, groups, anchors, truth, components, oracle, prepared)
        computed += 1
        energy = _energy(row)
        retained = mandatory or not reference_cutoff or energy > 1e-8 * variance
        potential = None
        if retained:
            potential = _energy(row - col if mask.bit_count() % 2 == 0 else row + col)
            size = row.nbytes + col.nbytes
            if spill is not None and memory + size > spill.resident_bytes:
                components[mask] = spill.store('search', row, col)
            else:
                components[mask] = row, col
                memory += size
            energies[mask] = energy
            prediction[:] += row
            if max_order is None or mask.bit_count() < max_order:
                heappush(frontier, (-potential, mask.bit_count(), mask))
        if last_singleton:
            initial_complete = True
        return progress(mask, retained, potential, energy)

    def add_block(masks, mandatory=False):
        """Only batch nodes whose evaluation is already required by this expansion."""
        nonlocal mse
        first = 0
        while first < len(masks):
            count = 1
            if batch_siblings:
                # Bound transient layouts and oracle results even with long sequences
                # or a full vocabulary. Keep at least one node on the streaming path.
                n = len(anchors)
                per_node = n*n * (3*anchors[0].nbytes + truth[0].nbytes + 16*n + 160)
                count = min(len(masks)-first, max(1, (8 << 20) // per_node))
                if max_nodes is not None:
                    count = min(count, max(1, max_nodes-computed))
                if max_queries is not None:
                    count = min(count, max(1, (max_queries-len(oracle.seen)) // (n*n)))
                if spill is None and max_component_bytes is not None:
                    count = min(count, max(1, (max_component_bytes-memory) // (2*truth.nbytes)))
            if count == 1:
                mse = add(masks[first], mandatory, mandatory and first+1 == len(masks))
            else:
                batch = masks[first:first+count]
                layouts = [_hybrid_layout(oracle, anchors, anchors, _group_columns(mask, groups), True)
                           for mask in batch]
                pooled = oracle.pooled_values(layouts)
                for j, (mask, layout) in enumerate(zip(batch, layouts), start=first+1):
                    mse = add(mask, mandatory, mandatory and j == len(masks), (layout, pooled))
                del pooled, layouts, layout
            first += count

    reason = None
    try:
        truth = oracle.values(anchors)
        oracle.pin(anchors, truth)
        for name, indices in (("focus", focus), ("decision", decisions), ("projection", projection)):
            if indices is not None and (indices.ndim != 1 or (name != "focus" and not indices.size)
                                        or np.any(indices < 0) or np.any(indices >= truth.shape[1])):
                raise ValueError(f"{name} indices must specify evaluator output columns")
        if projection is not None and len(np.unique(projection)) != len(projection):
            raise ValueError("projection indices must be distinct")
        variance = _variance(truth)
        row = np.broadcast_to(truth.mean(axis=0), truth.shape)
        components[0] = row, truth
        prediction = row.copy()
        computed, memory = 1, truth.nbytes + row[0].nbytes
        mse = progress(0, True)
        add_block([1 << index for index in range(len(groups))], mandatory=True)
        full_size = 1 << len(groups)
        while frontier and (len(components) < full_size if exhaustive else mse > epsilon * variance):
            oracle.check()
            _, _, parent = heappop(frontier)
            expanded += 1
            eligible = []
            for index in range(len(groups)):
                child = parent | (1 << index)
                if child != parent:
                    candidates[child] += 1
                    if candidates[child] == child.bit_count():
                        eligible.append(child)
            add_block(eligible)
        if exhaustive and len(components) == full_size:
            status = "exhaustive"
        else:
            status = "epsilon" if mse <= epsilon * variance else "frontier_exhausted"
        if (status == "frontier_exhausted" and max_order is not None and max_order < len(groups)
                and any(mask.bit_count() == max_order for mask in components)):
            status = "order_limit"
    except BudgetStop as exc:
        status, reason = exc.status, str(exc)
    except TimeoutError as exc:
        status, reason = "deadline", str(exc)

    search_seconds = time.monotonic() - start
    result = dict(status=status, reason=reason, converged=status == "epsilon", epsilon=epsilon,
                  anchor_variance=variance, anchor_mse=trace[-1]['mse'] if trace else None,
                  reference_cutoff=bool(reference_cutoff), computed_nodes=computed,
                  retained_nodes=len(components), expanded_nodes=expanded, support=list(components),
                  maximum_order=max((mask.bit_count() for mask in components), default=0),
                  initialization_complete=initial_complete, search_seconds=search_seconds,
                  search=oracle.counts(), trace=trace, output_channels=0 if truth is None else truth.shape[1],
                  training=None, holdout=None)
    if exhaustive:
        result['exhaustive_requested'] = True
        result['exhaustive_complete'] = status == 'exhaustive'
        result['converged'] = status == 'exhaustive' and mse <= epsilon * variance
    if prediction is not None and not support_only:
        result.update(training=_evaluated_quality(truth, prediction, decisions, projection),
                      orders=_order_summary(components, energies, truth, variance),
                      native=_native_summary(components, truth, prediction, groups, focus, collect_details))
        if return_arrays:
            result.update(anchor_truth=truth, anchor_prediction=prediction)
    if holdout is not None and initial_complete:
        components.clear()
        if spill is not None:
            spill.release()
        validation_start = time.monotonic()
        validation = _Oracle(evaluate, cache, batch_size, max_holdout_queries, end, deadline, guard)
        validation.pin(anchors, truth)
        checkpoints = []
        unqueried = np.array([row.tobytes() not in oracle.seen for row in holdout])
        try:
            quality, y, yhat = _heldout(validation, holdout, anchors, truth, groups,
                                      result["support"], decisions, projection, checkpoints, collect_details, spill)
            result["holdout"] = dict(status="complete", **quality)
            if collect_details:
                result["holdout"]["focused_outputs"] = dict(
                    indices=focus.tolist(), truth=y[:, focus].tolist(), prediction=yhat[:, focus].tolist(),
                )
            if np.any(unqueried) and not np.all(unqueried):
                result["holdout"]["unqueried_only"] = _evaluated_quality(
                    y[unqueried], yhat[unqueried], decisions, projection)
            if return_arrays:
                result.update(holdout_truth=y, holdout_prediction=yhat)
        except BudgetStop as exc:
            result["holdout"] = dict(status=exc.status, reason=str(exc))
        except TimeoutError as exc:
            result["holdout"] = dict(status="deadline", reason=str(exc))
        result["holdout"].update(validation.counts(), seconds=time.monotonic() - validation_start,
                                 checkpoints=checkpoints,
                                 holdout_rows_already_queried_during_search=int((~unqueried).sum()))
    result["total_seconds"] = time.monotonic() - start
    if spill is not None:
        result['component_spill'] = dict(resident_budget_bytes=spill.resident_bytes, **spill.stats)
    return result
