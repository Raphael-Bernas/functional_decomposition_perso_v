from itertools import product

import numpy as np
import pytest

from compare_game import DonorGame
from lattice import run_search
from scaling_methods import fit


@pytest.mark.parametrize('order, expected_r2, expected_stop', [(1, 0., 'order_limit'), (2, 1., 'epsilon')])
def test_search_diagnostics_match_anchor_objective_for_grouped_inputs(order, expected_r2, expected_stop):
    a = np.array(list(product((0, 1), repeat=3)))
    # The first and last columns form one feature. The second feature interacts with it.
    anchors = np.column_stack((a, a[:, 0]))
    groups = [(0, 3), (1,), (2,)]

    def evaluate(x):
        interaction = (x[:, 0] + x[:, 3] - 1) * (2 * x[:, 1] - 1)
        return np.column_stack((.5 + .2 * interaction, .5 - .2 * interaction))

    def search(k):
        return run_search(anchors, groups, evaluate, max_order=k, epsilon=.01,
                          reference_cutoff=True, support_only=True, batch_siblings=True)

    game = DonorGame(anchors, anchors, groups, evaluate)
    prediction, info = fit('lattice', order, len(groups), game, search, [7],
                           output_shape=(len(anchors), 2))
    y = evaluate(anchors)
    # At the full selector the game returns each original anchor's model output.
    variance = np.square(y - y.mean(axis=0)).sum(axis=1).mean()
    mse = np.square(y - prediction[0]).sum(axis=1).mean()
    assert info['search_anchor_variance'] == pytest.approx(variance)
    assert info['search_anchor_mse'] == pytest.approx(mse, abs=1e-14)
    assert info['search_anchor_r2'] == pytest.approx(expected_r2, abs=1e-14)
    assert info['search_status'] == expected_stop
    assert info['search_converged'] is (expected_stop == 'epsilon')
    assert info['search_epsilon'] == .01 and info['search_energy_cutoff'] is True
    assert info['eligible_terms'] == (3 if order == 1 else 6)
    assert info['terms_count'] <= info['searched_terms'] <= info['eligible_terms']
    assert info['search_fraction'] == info['searched_terms'] / info['eligible_terms']
    assert info['retained_fraction'] == info['terms_count'] / info['eligible_terms']


def test_constant_anchor_outputs_have_zero_mse_and_undefined_r2():
    anchors = np.arange(6).reshape(3, 2)
    groups = [(0,), (1,)]
    evaluate = lambda rows: np.ones((len(rows), 1))
    game = DonorGame(anchors, anchors, groups, evaluate)
    _, info = fit('lattice', 2, 2, game, lambda k: run_search(anchors, groups, evaluate,
                  max_order=k, support_only=True), [3], output_shape=(len(anchors), 1))
    assert info['search_converged']
    assert info['search_anchor_variance'] == info['search_anchor_mse'] == 0.
    assert info['search_anchor_r2'] is None
