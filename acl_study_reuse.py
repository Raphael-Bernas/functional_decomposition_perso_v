"""Discover reusable word-group supports on source lexicons and refit on unseen lexicons.

Each raw ID denotes a whole rendered sentence in C-order over six ternary slots.
A policy contains no model responses. Source IDs must belong to one construction.
"""

from __future__ import annotations

from itertools import product
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from fair_lattice import fit_lattice

SHAPE = (3,) * 6
ROWS = np.array(list(product(range(3), repeat=6)), dtype=np.int64)
WEIGHTS = 3 ** np.arange(5, -1, -1)
SLOTS = 1 << np.arange(6)
MASKS = np.arange(64)
BITS = (MASKS[:, None] & SLOTS) != 0
ORDER = BITS.sum(axis=1)
BASE = frozenset(map(int, MASKS[ORDER <= 1]))
CANDIDATES = tuple(map(int, MASKS[(ORDER == 2) | (ORDER == 3)]))
LOWER = tuple(frozenset(map(int, MASKS[(MASKS & s) == MASKS])) for s in MASKS)


def _grid(values):
    arr = np.asarray(values, dtype=float)
    if arr.shape not in (SHAPE, (len(ROWS),)) or not np.isfinite(arr).all():
        raise ValueError("Expected a finite scalar response for each of the 729 sentences")
    return arr.reshape(-1)


def _charge(support):
    # Each changed coordinate has two non-reference settings.
    return sum(2 ** int(mask).bit_count() for mask in support)


def predict_reuse(support, pivot_id, oracle):
    """Buy exactly the indicated support's stencils. Return all predictions and purchased row IDs."""
    nodes = sorted(set(map(int, support)))
    if (
        not nodes
        or nodes[0] != 0
        or nodes[-1] >= len(MASKS)
        or any(not LOWER[s].issubset(nodes) for s in nodes)
    ):
        raise ValueError("The retained support must include every subset and the empty set")
    if not 0 <= pivot_id < len(ROWS):
        raise ValueError("Invalid reference sentence")
    pivot = ROWS[pivot_id]
    changed = (ROWS != pivot) @ SLOTS
    paid = np.flatnonzero(np.isin(changed, nodes))
    values = np.asarray(oracle(paid), dtype=float).reshape(-1)
    if len(values) != len(paid) or not np.isfinite(values).all():
        raise ValueError("Oracle must return a finite scalar for each requested input")
    measured = np.full(len(ROWS), np.nan)
    measured[paid] = values
    # Sum the original anchored Möbius recurrence over retained groups. Each
    # hybrid f(y_T, pivot_-T) has the following integer net multiplicity.
    pred = np.zeros(len(ROWS))
    for t in nodes:
        net = sum((-1) ** (s.bit_count() - t.bit_count()) for s in nodes if t & s == t)
        if net:
            mixed = np.where(BITS[t], ROWS, pivot) @ WEIGHTS
            pred += net * measured[mixed]
    if not np.isfinite(pred).all() or len(paid) != _charge(nodes):
        raise RuntimeError("Invalid compiled stencil")
    return pred, paid


def _draw_balanced(rng, n, exclude=()):
    levels = np.repeat(np.arange(3), n // 3)
    for _ in range(1000):
        rows = np.column_stack([rng.permutation(levels) for _ in SHAPE])
        ids = rows @ WEIGHTS
        if len(set(ids)) == n and not np.isin(ids, exclude).any():
            return rows
    raise RuntimeError("Could not generate distinct balanced sentences")


def _lattice_design(raw, rng):
    anchors = _draw_balanced(rng, 9)
    seen = np.zeros(len(ROWS), dtype=bool)

    def evaluate(rows):
        ids = rows @ WEIGHTS
        seen[ids] = True
        return raw[ids][:, None]

    # Discovery alone. No target coefficients are requested or used here.
    _, result = fit_lattice(
        anchors,
        anchors,
        [(i,) for i in range(6)],
        evaluate,
        [],
        epsilon=0.05,
        reference_cutoff=True,
        return_predictions=False,
    )
    if not result["complete_singletons"] or result["status"] not in {
        "epsilon",
        "frontier_exhausted",
    }:
        raise RuntimeError(f"Incomplete calibration search: {result['status']}")
    return {
        "support": sorted(map(int, result["support"])),
        "source_inputs": int(seen.sum()),
        "anchor_ids": (anchors @ WEIGHTS).tolist(),
        "stop": result["status"],
    }


def _categorical_basis():
    contrasts = np.array(
        [
            [1 / np.sqrt(2), 1 / np.sqrt(6)],
            [-1 / np.sqrt(2), 1 / np.sqrt(6)],
            [0.0, -2 / np.sqrt(6)],
        ]
    ) * np.sqrt(3)
    blocks, labels = [], []
    for s in MASKS[ORDER <= 3]:
        values = np.ones((len(ROWS), 1))
        for k in np.flatnonzero(BITS[s]):
            values = (values[:, :, None] * contrasts[ROWS[:, k], None, :]).reshape(len(ROWS), -1)
        blocks.append(values)
        labels.extend([s] * values.shape[1])
    return np.column_stack(blocks), np.array(labels)


DESIGN, LABELS = _categorical_basis()


def _sparse_path(train_ids, outcomes, cap):
    # Coefficients and normalization are separate across source lexicons. Support is shared.
    x_all = DESIGN[train_ids]
    scaled = (outcomes - outcomes.mean(axis=1, keepdims=True)) / np.maximum(
        outcomes.std(axis=1, keepdims=True), 1e-5
    )
    gram = np.swapaxes(x_all, 1, 2) @ x_all
    xy = np.einsum("sic,si->sc", x_all, scaled)
    matrix = gram + np.diag(np.where(LABELS == 0, 0.0, 0.0005 * train_ids.shape[1]))

    def loss(nodes):
        ix = np.flatnonzero(np.isin(LABELS, list(nodes)))
        coef = np.linalg.solve(matrix[:, ix[:, None], ix], xy[:, ix, None])[..., 0]
        err = scaled - np.einsum("sic,sc->si", x_all[:, :, ix], coef)
        return np.mean(err**2)

    path = [BASE]
    current_loss = loss(BASE)
    while True:
        best_gain = 1e-12
        next_nodes = None
        for candidate in CANDIDATES:
            nodes = path[-1] | LOWER[candidate]
            added = nodes - path[-1]
            if not added or _charge(nodes) > cap:
                continue
            trial_loss = loss(nodes)
            gain = (current_loss - trial_loss) / _charge(added)
            if gain > best_gain:
                best_gain, next_nodes, next_loss = gain, nodes, trial_loss
        if next_nodes is None:
            return path
        path.append(next_nodes)
        current_loss = next_loss


def _validated_design(path, tables, train_ids, seed, validation_size):
    # Use disjoint, distant validation sentences for the actual compiled predictor.
    squared_error = np.zeros(len(path))
    receipts = []
    for i, raw in enumerate(tables):
        rng = np.random.default_rng([seed, i, 19])
        pivot = int(rng.integers(len(ROWS)))
        far = np.flatnonzero((ROWS != ROWS[pivot]).sum(axis=1) >= 4)
        validation = rng.choice(np.setdiff1d(far, train_ids[i]), validation_size, replace=False)
        seen = np.zeros(len(ROWS), dtype=bool)
        seen[train_ids[i]] = True
        seen[validation] = True
        for j, nodes in enumerate(path):
            prediction, paid = predict_reuse(nodes, pivot, raw.__getitem__)
            if np.isin(paid, validation).any():
                raise RuntimeError("A source validation text entered the fitting stencil")
            seen[paid] = True
            squared_error[j] += np.mean((prediction[validation] - raw[validation]) ** 2)
        receipts.append(
            {
                "training_inputs": len(train_ids[i]),
                "validation_inputs": len(validation),
                "extra_stencil_inputs": int(seen.sum() - len(validation) - len(train_ids[i])),
                "pivot_id": pivot,
                "source_inputs": int(seen.sum()),
            }
        )
    rmse = np.sqrt(squared_error / len(tables))
    pick = int(np.flatnonzero(rmse <= rmse.min() + 0.01 + 1e-14)[0])
    return (
        path[pick],
        receipts,
        {
            "validation_rmse": rmse.tolist(),
            "prefix_target_inputs": [_charge(s) for s in path],
            "chosen_prefix": pick,
            "rmse_tolerance": 0.01,
        },
    )


SPARSE_VALIDATION = {"sparse_validated": (81, 96), "sparse_source_capped": (97, 32)}
ARMS = ("lattice_union", "sparse_fixed29", *SPARSE_VALIDATION, "all_pairs", "all_pairs_triples")


def _sources(sources):
    ids = sorted(sources)
    if len(ids) < 2 or not all(isinstance(s, str) and s for s in ids):
        raise ValueError("At least two named calibration lexicons are required")
    return ids


def _discover_arm(method, tables, ids, prior_groups, seed):
    costs = [0] * len(tables)
    extra = {}
    if method == "lattice_union":
        fits = [
            _lattice_design(table, np.random.default_rng([seed, i, 7]))
            for i, table in enumerate(tables)
        ]
        nodes = set.union(*(set(fit["support"]) for fit in fits))
        costs = [f["source_inputs"] for f in fits]
        extra = {"source_fits": dict(zip(ids, fits))}
    elif method in ("sparse_fixed29", *SPARSE_VALIDATION):
        train_ids = np.stack(
            [
                np.random.default_rng([seed, i, 13]).choice(len(ROWS), 73, replace=False)
                for i in range(len(tables))
            ]
        )
        y = np.stack([raw[ix] for raw, ix in zip(tables, train_ids)])
        with threadpool_limits(limits=1, user_api="blas"):
            if method == "sparse_fixed29":
                nodes = _sparse_path(train_ids, y, 29)[-1]
                costs = [73] * len(tables)
            else:
                cap, nval = SPARSE_VALIDATION[method]
                path = _sparse_path(train_ids, y, cap)
                nodes, receipts, scores = _validated_design(path, tables, train_ids, seed, nval)
                costs = [r["source_inputs"] for r in receipts]
                extra = {"validation_by_case": dict(zip(ids, receipts)), **scores}
    elif method in ("all_pairs", "all_pairs_triples"):
        nodes = set(MASKS[ORDER <= (2 if method == "all_pairs" else 3)])
    elif method == "linguistic_prior" and prior_groups is not None:
        nodes = set(BASE)
        for group in prior_groups:
            if not group or len(set(group)) != len(group) or any(i not in range(6) for i in group):
                raise ValueError(f"Invalid predeclared group: {group}")
            nodes.update(LOWER[sum(1 << int(i) for i in group)])
    else:
        raise ValueError(f"Invalid or unavailable frozen-support method: {method}")
    return {
        "support": sorted(map(int, nodes)),
        "source_inputs": sum(costs),
        "source_inputs_by_case": dict(zip(ids, costs)),
        "target_inputs": _charge(nodes),
        **extra,
    }


def discover_policies(calibration, *, prior_groups=None, seed=1729):
    """Freeze one family's policies using only its supplied source lexicons, returning JSON data."""
    ids = _sources(calibration)
    tables = [_grid(calibration[k]) for k in ids]
    methods = (*ARMS, "linguistic_prior") if prior_groups is not None else ARMS
    return {
        "shape": list(SHAPE),
        "source_ids": ids,
        "seed": int(seed),
        "arms": {m: _discover_arm(m, tables, ids, prior_groups, seed) for m in methods},
    }


class _ColdSource:
    """Cache only rows actually purchased from one source lexicon by this method."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.values = np.full(len(ROWS), np.nan)
        self.batches = 0

    def __getitem__(self, ids):
        unique = np.unique(ids)
        new = unique[np.isnan(self.values[unique])]
        if len(new):
            outputs = np.asarray(self.oracle(new), dtype=float)
            if outputs.shape != new.shape or not np.isfinite(outputs).all():
                raise ValueError("Source oracle must return a finite scalar per requested sentence")
            self.values[new] = outputs
            self.batches += 1
        return self.values[ids]


def time_reuse_source(
    method, source_oracles, *, seed=1729, prior_groups=None, synchronize=None, audit_tables=None
):
    """Pay for actual adaptive source discovery. Each invocation starts with empty caches.

    Source callbacks accept batches of C-order sentence IDs and return a scalar per ID.
    For CUDA, supply a device synchronization callback to mark both timing boundaries.
    Model/tokenizer setup and collecting the returned audit receipts are outside timing.
    """
    ids = _sources(source_oracles)
    if synchronize is not None:
        synchronize()
    start = perf_counter()
    tables = [_ColdSource(source_oracles[k]) for k in ids]
    arm = _discover_arm(method, tables, ids, prior_groups, seed)
    if synchronize is not None:
        synchronize()
    elapsed = perf_counter() - start
    receipts = {k: np.flatnonzero(np.isfinite(t.values)).tolist() for k, t in zip(ids, tables)}
    if {k: len(rows) for k, rows in receipts.items()} != arm["source_inputs_by_case"]:
        raise RuntimeError("Frozen-support discovery cost differs from actual purchases")
    drift = None
    if audit_tables is not None:
        # Inspect only the purchased rows, after their adaptive search and the cost timer finish.
        drift = max(
            (
                float(np.max(np.abs(t.values[receipts[k]] - audit_tables[k][receipts[k]])))
                for k, t in zip(ids, tables)
                if receipts[k]
            ),
            default=None,
        )
    return {
        "method": method,
        "seed": int(seed),
        "status": "ok",
        "seconds": elapsed,
        "timing_mode": "cold_source_discovery",
        "max_abs_paid_difference": drift,
        "arm": arm,
        "source_inputs": arm["source_inputs"],
        "raw_ids_by_case": receipts,
        "request_batches": sum(t.batches for t in tables),
    }


def _metrics(pred, truth):
    if truth.size == 0:
        return None, None
    variance = float(((truth - truth.mean(axis=0)) ** 2).mean())
    error = pred - truth
    r2 = float(1 - np.mean(error**2) / variance) if variance > 1e-14 else None
    return r2, float(np.mean(np.abs(error)))


def _validate_target(policies, item_id):
    if item_id in policies["source_ids"] or policies["shape"] != list(SHAPE):
        raise ValueError("Reuse scoring requires a held-out item with matching shape")


def _audit(policies, raw, pivot, rng):
    # This common test set excludes every method's stencil, even when only one fit is being timed.
    changed = (ROWS != ROWS[pivot]) @ SLOTS
    all_support = set().union(*(arm["support"] for arm in policies["arms"].values()))
    common = ((ROWS != ROWS[pivot]).sum(axis=1) >= 4) & ~np.isin(changed, list(all_support))
    recipients = _draw_balanced(rng, 12, [pivot])
    donor_ids = np.setdiff1d(np.arange(len(ROWS)), np.r_[pivot, recipients @ WEIGHTS])
    hybrid = ((BITS * WEIGHTS) @ recipients.T)[:, :, None] + (
        ((~BITS) * WEIGHTS) @ ROWS[donor_ids].T
    )[:, None, :]
    return common, hybrid, raw[hybrid].mean(axis=-1)


def _score_target(item_id, seed, pivot, method, arm, pred, paid, raw, audit):
    common, hybrid, donor_truth = audit
    common_r2, common_mae = _metrics(pred[common], raw[common])
    raw_r2, raw_mae = _metrics(pred, raw)
    donor_r2, donor_mae = _metrics(pred[hybrid].mean(axis=-1), donor_truth)
    return {
        "case_id": item_id,
        "method": method,
        "seed": int(seed),
        "pivot_id": pivot,
        "source_inputs": arm["source_inputs"],
        "target_inputs": len(paid),
        "paid_terms": len(arm["support"]) - 1,
        "max_order": max(s.bit_count() for s in arm["support"]),
        "common_n": int(common.sum()),
        "common_r2": common_r2,
        "common_mae": common_mae,
        "raw_r2": raw_r2,
        "raw_mae": raw_mae,
        "fresh_donor_r2": donor_r2,
        "fresh_donor_mae": donor_mae,
        "fresh_donors": hybrid.shape[2],
        "recipients": hybrid.shape[1],
    }


def evaluate_reuse(policies, item_id, values, *, seeds=(1729, 1730, 1731)):
    """Refit frozen supports at new pivot sentences; score every arm on identical common rows."""
    _validate_target(policies, item_id)
    raw = _grid(values)
    out = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 41])
        pivot = int(rng.integers(len(ROWS)))
        audit = _audit(policies, raw, pivot, rng)
        for name, arm in policies["arms"].items():
            pred, paid = predict_reuse(arm["support"], pivot, raw.__getitem__)
            out.append(_score_target(item_id, seed, pivot, name, arm, pred, paid, raw, audit))
    return out


def time_reuse_target(policies, item_id, values, seed, method, oracle, *, synchronize=None):
    """Time one new-item fit on a live model and audit its predictions on independent stored truth.

    The caller supplies the complete frozen multi-method family policy, a new oracle without an
    output cache, and the same 729 scalar scores used in the audit. Only the oracle is used to
    construct predictions. Its single stencil request lets the oracle batch by model-input length.
    """
    _validate_target(policies, item_id)
    arm = policies["arms"][method]
    if synchronize is not None:
        synchronize()
    start = perf_counter()
    rng = np.random.default_rng([seed, 41])
    pivot = int(rng.integers(len(ROWS)))
    pred, paid = predict_reuse(arm["support"], pivot, oracle)
    if synchronize is not None:
        synchronize()
    elapsed = perf_counter() - start
    raw = _grid(values)
    audit = _audit(policies, raw, pivot, rng)
    row = _score_target(item_id, seed, pivot, method, arm, pred, paid, raw, audit)
    return {
        **row,
        "status": "ok",
        "seconds": elapsed,
        "timing_mode": "cold_target_compile",
        "raw_ids": paid.tolist(),
        "max_abs_paid_difference": float(np.max(np.abs(pred[paid] - raw[paid]))),
    }
