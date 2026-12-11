import numpy as np
import pytest

from fair_lattice import fit_lattice
from frontier_lattice import predict_lattice, run_lattice
from lattice import run_search
from scaling_eval import FitLimit, bits


class Meter:
    def __init__(self, func, limit=None):
        self.func = func
        self.limit = limit
        self.seen = {}

    def __call__(self, rows):
        keys = [tuple(row) for row in rows]
        missing = dict.fromkeys(k for k in keys if k not in self.seen)
        if self.limit is not None and len(self.seen) + len(missing) > self.limit:
            raise FitLimit("physical query budget")
        if missing:
            self.seen.update(zip(missing, self.func(np.array(list(missing))), strict=True))
        return np.stack([self.seen[k] for k in keys])

    def counters(self):
        return {"queries": len(self.seen)}


@pytest.mark.parametrize("degree", [2, 3, 5])
@pytest.mark.parametrize("gate", [False, True])
def test_native_matches_reference_but_deletion_readout_is_the_direct_game(degree, gate):
    masks = list(range(1 << degree))
    a = bits(masks, degree).astype(np.int64)
    a = np.column_stack((a, np.full(len(a), 99)))  # Immovable answer marker.
    groups = [(i,) for i in range(degree)]

    def f(rows):
        parity = (-1.)**rows[:, :-1].sum(axis=1)
        return np.column_stack((.5+.25*parity, .5-.25*parity))

    meter = Meter(f)
    info = run_lattice(a, a[-1], groups, meter, mode="deletion", baseline=a[0],
                       reference_cutoff=gate, epsilon=.01, counters=meter.counters)
    ref = run_search(a, groups, f, epsilon=.01, reference_cutoff=gate, max_order=None,
                     max_nodes=None, max_component_bytes=None, support_only=True)
    assert info["support"] == ref["support"]
    assert info["status"] == ref["status"]
    assert info["readout_donors"] == 1
    assert len(meter.seen) == 1 << degree
    expected_const = f(a[:1])[0]
    np.testing.assert_array_equal(info["coefficients"][0], expected_const)
    if not gate or degree == 2:
        assert info["max_order"] == degree
        np.testing.assert_allclose(predict_lattice(info["support"], info["coefficients"], masks), f(a))
    elif degree >= 3:
        assert info["status"] == "frontier_exhausted"


def test_each_paid_prefix_has_its_own_anchor_loss_on_pooled_singletons():
    d = 13
    a = np.array([[0]*d, [1]*d], dtype=int)
    w = 2.**np.arange(d)
    eval_rows = lambda rows: (rows @ w)[:, None]
    groups = [(i,) for i in range(d)]
    _, info = fit_lattice(a, a, groups, eval_rows, [], include_coefficients=True)
    # All 13 singletons fit in one search block but separate recipient checkpoints.
    partial = next(b for b in info["paid_blocks"] if b["paid_count"] == 9)
    predictions = info["coefficients"][:9].sum(axis=0)
    mse = np.mean(np.square(eval_rows(a) - predictions))
    assert partial["anchor_mse"] == mse > info["anchor_mse"]
    assert info["anchor_mse"] == 0.


def test_threshold_snapshots_match_separate_fits_and_frozen_swaps():
    rng = np.random.default_rng(42)
    d, a = 5, rng.integers(0, 3, size=(8, 5))
    x = np.arange(d) % 3
    lut = rng.normal(size=(3**d, 2))
    f = lambda rows: lut[rows @ (3**np.arange(d))]
    groups = [(i,) for i in range(d)]
    meter = Meter(f)
    info = run_lattice(a, x, groups, meter, epsilon=.01, counters=meter.counters)
    for tol in [.1, .05, .01]:
        competitor = Meter(f)
        duplicate = run_lattice(a, x, groups, competitor, epsilon=tol)
        stop = info["threshold_stops"][tol]
        count = stop["paid_count"]
        assert stop["cost"] == competitor.counters()
        assert duplicate["support"] == info["support"][:count]
        np.testing.assert_array_equal(duplicate["coefficients"], info["coefficients"][:count])
        assert stop["anchor_mse"] == duplicate["anchor_mse"]
    # For every retained coalition all its proper subsets are retained, so
    # the anchored predictor at that coalition must equal the donor game.
    use = bits(info["support"], d)
    direct = np.stack([f(np.where(m, x, a)).mean(axis=0) for m in use])
    np.testing.assert_allclose(predict_lattice(info["support"], info["coefficients"], info["support"]),
                               direct, atol=1e-14)
    assert info["native_loss"] == pytest.approx(info["anchor_sse"]/info["anchor_sst"])


def test_budget_interruption_and_constant_anchor_bank():
    a = np.array([[0, 0, 0], [1, 1, 1]])
    f = lambda rows: rows.sum(axis=1, keepdims=True).astype(float)
    meter = Meter(f, limit=2)
    info = run_lattice(a, a[-1], [(0,), (1,), (2,)], meter, counters=meter.counters)
    assert info["status"] == "query_budget" and info["support"] == [0]
    assert info["threshold_stops"] == {}
    assert info["native_loss"] == 1.
    assert info["paid_blocks"][-1]["cost"] == meter.counters()
    flat = run_lattice(a, a[-1], [(0,), (1,), (2,)], lambda rows: np.ones((len(rows), 2)))
    assert flat["native_loss"] is None and flat["anchor_sst"] == 0.
