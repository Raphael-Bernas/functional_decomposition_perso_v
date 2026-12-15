"""Finite deletion-game ports of the two searches introduced in upstream 5f7414d.

A retained bit in a mask copies the corresponding original token. Coordinates
are selected jointly for the full output vector using squared Euclidean norm.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Checkpoint:
    n_terms: int  # includes the intercept
    fit_queries: int  # size of the paid physical-input prefix
    loss: float
    variance: float
    computed: int  # nonempty candidate components evaluated, including rejected candidates


@dataclass
class SearchPath:
    support: np.ndarray
    original: np.ndarray
    centered: np.ndarray
    marginals: np.ndarray  # mean over donors, per selected term and foreground anchor
    checkpoints: list[Checkpoint]
    paid_ids: np.ndarray
    status: str
    logical_rows: int  # requested before physical cache, including repeated hybrids


@lru_cache(maxsize=None)
def proper_subsets(mask):
    """Match upstream powerset order: cardinality, then lexicographic."""
    bits = [1 << i for i in range(mask.bit_length()) if mask & (1 << i)]
    return tuple(sum(u) for r in range(len(bits)) for u in combinations(bits, r))


def energy(rows):
    return float(np.square(rows).sum() / len(rows))


def search_path(truth, physical_ids, anchor_masks, variant, *, tolerance=1e-12, n_min_candidates=100):
    """Return each legal search checkpoint and its cumulative cold query price.

    'adaptive_new' commits its mandatory additive initialization in one block.
    'adaptive_vin' pays for all pending candidates before committing its winner.
    Both use original and all-deleted anchors to expose the two downstream
    recipient coefficient bases at zero additional physical cost for the
    recurrence. A sole eligible donor at index zero is included.
    """
    y = np.asarray(truth, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    ids = np.asarray(physical_ids, dtype=int)
    a = np.asarray(anchor_masks, dtype=int)
    full = len(y) - 1
    d = full.bit_length()
    if (y.ndim != 2 or not d or len(y) != 1 << d or ids.shape != (len(y),)
            or a.ndim != 1 or not np.isin([0, full], a).all() or np.any((a < 0) | (a > full))
            or not np.isfinite(tolerance) or tolerance < 0 or n_min_candidates < 1):
        raise ValueError('Invalid deletion grid, anchors, tolerance or candidate quota.')
    if variant not in ('adaptive_new', 'adaptive_vin'):
        raise ValueError(f'Unknown search {variant!r}')
    i_full = int(np.flatnonzero(a == full)[0])
    i_empty = int(np.flatnonzero(a == 0)[0])
    # Scoring sees only data acquired through request(). Independent external
    # audit may use the complete grid after search and validation.
    paid = {}
    logical_rows = 0

    def request(masks):
        nonlocal logical_rows
        masks = np.asarray(masks, dtype=int)
        logical_rows += masks.size
        paid.update(dict.fromkeys(ids[masks.ravel()].tolist()))
        return y[masks]

    target = request(a)
    if variant == 'adaptive_vin':
        # Upstream separately fetches h(foreground) and h(background). They
        # coincide here, so the second request adds rows but no physical keys.
        request(a)
    n = len(a)
    projected = np.broadcast_to(target.mean(axis=0), target.shape).copy()
    variance = energy(target - projected)
    loss = variance
    support = [0]
    matrices = {0: np.broadcast_to(target, (n, *target.shape))}
    rows = {0: projected.copy()}
    observed_original = {0: target[i_empty].copy()}
    observed_centered = {0: target[i_full].copy()}
    potentials = {}
    priorities = {}
    checkpoints = []
    bits = [1 << i for i in range(d)]
    candidates = []
    proposed = Counter()

    def extend(mask):
        # The input order resolves exact score ties in both upstream procedures.
        for b in bits:
            if b & mask:
                continue
            child = b | mask
            proposed[child] += 1
            if proposed[child] == child.bit_count():
                candidates.append(child)

    def evaluate(mask):
        # The donor stays outside the selected coordinates. In parent-potential
        # search any shared coordinate makes the anchored component exactly zero.
        hybrid = (a[:, None] & mask) | (a[None, :] & (full ^ mask))
        if variant == 'adaptive_vin':
            h = request(hybrid).copy()
            for v in proper_subsets(mask):
                h -= matrices[v]
        else:
            active = ((a[:, None] ^ a[None, :]) & mask) == mask
            h = np.zeros((n, n, y.shape[1]))
            values = request(hybrid[active]).copy()
            for v in proper_subsets(mask):
                values -= matrices[v][active]
            h[active] = values
        matrices[mask] = h
        row = rows[mask] = h.mean(axis=1)
        col = h.mean(axis=0)
        if variant == 'adaptive_new':
            potentials[mask] = (-1)**mask.bit_count() * col - row
            priorities[mask] = energy(potentials[mask])
        else:
            priorities[mask] = energy(col)

    def commit(mask):
        nonlocal projected, loss
        support.append(mask)
        forward = matrices[mask][i_full, i_empty]
        reverse = matrices[mask][i_empty, i_full]
        observed_original[mask], observed_centered[mask] = forward, reverse
        projected += rows[mask]
        loss = energy(target - projected)

    def checkpoint():
        checkpoints.append(Checkpoint(len(support), len(paid), loss, variance, len(matrices) - 1))

    if variant == 'adaptive_new':
        for b in bits:
            evaluate(b)
            commit(b)
        checkpoint()
        # The source sets priorities of extended singletons to -1 in this
        # separate list. Parent-potential updates do not re-sort the list.
        singletons = sorted(bits, key=lambda b: -priorities[b])
    else:
        candidates.extend(bits)
        # Intercept-only VIN at its own paid minimum; the caller separately
        # supplies the usual intact-only baseline at one query.
        checkpoint()

    while loss > tolerance * variance and len(support) < (1 << d):
        if variant == 'adaptive_new':
            while singletons and len(candidates) < n_min_candidates:
                extend(singletons.pop(0))
            if not candidates:
                break
            def parent_priority(mask):
                return sum(priorities[mask ^ b] for b in bits if b & mask) / mask.bit_count()
            chosen = max(candidates, key=parent_priority)
            candidates.remove(chosen)
            extend(chosen)
            evaluate(chosen)
            for parent in proper_subsets(chosen):
                if parent:
                    potentials[parent] -= rows[chosen]
                    priorities[parent] = energy(potentials[parent])
        else:
            if not candidates:
                break
            for mask in candidates:
                if mask not in matrices:
                    evaluate(mask)
            chosen = max(candidates, key=priorities.__getitem__)
            candidates.remove(chosen)
            extend(chosen)
        commit(chosen)
        checkpoint()

    # With all-deleted and intact in the bank, both recipient coefficients
    # are entries of H. This is equivalent to the two opposite Möbius transforms.
    return SearchPath(np.asarray(support), np.stack([observed_original[s] for s in support]),
                      np.stack([observed_centered[s] for s in support]),
                      np.stack([rows[s] for s in support]), checkpoints, np.asarray(list(paid)),
                      'epsilon' if loss <= tolerance * variance else 'frontier_exhausted', logical_rows)
