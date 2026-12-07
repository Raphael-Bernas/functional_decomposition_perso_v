from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lattice import run_search
from model import PromptOracle


def compare_search(anchors, groups, evaluate, **kwargs):
    kwargs = dict(batch_size=24, return_arrays=True, collect_details=True, focus_indices=[0]) | kwargs
    before, after = [run_search(anchors, groups, evaluate, batch_siblings=enabled, **kwargs)
                     for enabled in (False, True)]
    for key in ('status', 'computed_nodes', 'expanded_nodes', 'support', 'training', 'orders', 'native'):
        assert before[key] == after[key]
    np.testing.assert_array_equal(before['anchor_prediction'], after['anchor_prediction'])
    fields = ('mask', 'retained', 'potential', 'energy', 'r2', 'mse', 'initialization_complete')
    assert [tuple(row[k] for k in fields) for row in before['trace']] == [
        tuple(row[k] for k in fields) for row in after['trace']]
    assert before['search']['unique_queries'] == after['search']['unique_queries']
    return before, after


@pytest.mark.parametrize('order', [2, 3, 5])
@pytest.mark.parametrize('gate', [False, True])
def test_pooled_lattice_preserves_planted_interaction_and_energy_gate(order, gate):
    anchors = np.array(list(product((0, 1), repeat=order)))
    def parity(rows):
        return np.prod(2*rows-1, axis=1)
    _, result = compare_search(anchors, [[i] for i in range(order)], parity, reference_cutoff=gate,
                               max_order=order, epsilon=0.)
    recovered = order == 2 or not gate
    assert result['training']['r2'] == int(recovered)
    assert (2**order-1 in result['support']) == recovered


@pytest.mark.parametrize('bounds', [{}, {'max_queries': 47}, {'max_nodes': 7}, {'max_component_bytes': 660}])
def test_grouped_search_with_duplicate_rows_and_partial_limits(bounds):
    rng = np.random.default_rng(814)
    anchors = rng.integers(0, 11, (7, 9))
    anchors[3] = anchors[1]
    groups = [(0, 5), (1,), (2, 3), (4,), (6, 8), (7,)]
    def f(rows):
        x = rows.T.astype(np.float32)
        return np.column_stack((x[0]*x[3] + x[4], x[1]*x[6]*x[7] - x[2]*x[8]))/np.float32(7)
    before, after = compare_search(anchors, groups, f, max_order=3, point_cache_bytes=1<<20, **bounds)
    if not bounds:
        assert after['search']['oracle_batches'] < before['search']['oracle_batches']
    if 'max_queries' in bounds:
        assert after['status'] == 'query_budget'
        assert after['search']['unique_queries'] <= bounds['max_queries']


def test_128_positional_features_and_degenerate_target():
    anchors = np.random.default_rng(72).integers(0, 20, (4, 128))
    groups = [(i,) for i in range(128)]
    _, result = compare_search(anchors, groups, lambda x: x[:, 63] - x[:, 64] + x[:,127],
                               max_order=1)
    assert all(1 << i in result['support'] for i in (63, 64, 127))
    assert result['status'] == 'epsilon'
    constant = run_search(anchors, groups, lambda x: np.ones(len(x)), batch_siblings=True,
                          support_only=True)
    assert constant['converged'] and constant['initialization_complete']
    assert constant['training'] is None and len(constant['support']) == 129


def test_fast_projection_with_raw_option_probabilities_and_frozen_ids():
    fp = torch.Generator().manual_seed(297)
    logits = torch.randn(4, 300, generator=fp)
    model = SimpleNamespace(device='cpu', vocab=300,
                            logits=lambda rows: logits[rows[:, 0]], tokenizer=SimpleNamespace(decode=str))
    rows = np.arange(4).reshape(-1, 1)
    options = [5, 177, 298]
    frozen = list(range(20, 148))
    oracle = PromptOracle(model, rows[0], options, 2, targets={'top128_other', 'choice_raw_probability'},
                          frozen_top_ids=frozen)
    projection = oracle.evaluate('top128_other', rows)
    probabilities = torch.softmax(logits, dim=-1).numpy()
    np.testing.assert_allclose(projection[:, :-1], probabilities[:, frozen], rtol=2e-6)
    np.testing.assert_allclose(projection.sum(axis=1), 1, atol=2e-7)
    raw = oracle.evaluate('choice_raw_probability', rows)
    np.testing.assert_allclose(raw, probabilities[:, options], rtol=2e-6)
    np.testing.assert_allclose(oracle.evaluate('choice_probability', rows),
                               raw / raw.sum(-1, keepdims=True), rtol=2e-6)
