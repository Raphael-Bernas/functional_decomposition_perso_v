from itertools import product

import numpy as np
import pytest

from lattice import run_search


def test_grouped_column_means_match_direct_finite_differences():
    anchors = np.array([[1, 2, 1, 7], [1, 3, 5, 7], [1, 3, 5, 7], [4, 6, 2, 7]])
    holdout = np.array([[3, 4, 1, 7], [5, 8, 2, 7], [4, 2, 6, 7]])
    groups = [(0, 2), (1,)]

    def evaluate(rows):
        a, b, c, _ = rows.T.astype(float)
        return np.column_stack((a * b + c, b * c - a, 2 * a - b))

    out = run_search(anchors, groups, evaluate, holdout=holdout, epsilon=0,
                     max_nodes=3, projection_indices=[0, 2], focus_indices=[0], return_arrays=True,
                     batch_size=2, point_cache_bytes=1 << 20, collect_details=True)

    def explicit_additive(rows):
        baseline = evaluate(anchors).mean(axis=0)
        predictions = []
        for row in rows:
            value = baseline.copy()
            for group in groups:
                hybrid = anchors.copy()
                hybrid[:, group] = row[list(group)]
                value += evaluate(hybrid).mean(axis=0) - baseline
            predictions.append(value)
        return np.array(predictions)

    np.testing.assert_allclose(out["anchor_prediction"], explicit_additive(anchors))
    np.testing.assert_allclose(out["holdout_prediction"], explicit_additive(holdout))
    assert out["holdout"]["status"] == "complete"
    assert out["holdout"]["checkpoints"][-1]["evaluated_nodes"] == 3
    assert out["holdout"]["holdout_rows_already_queried_during_search"] == 0
    assert out['holdout']['orders'][-1]['count'] == 2
    np.testing.assert_allclose(out['holdout']['orders'][-1]['cumulative_r2'], out['holdout']['r2'])
    np.testing.assert_allclose(out['holdout']['focused_outputs']['prediction'], out['holdout_prediction'][:, [0]])
    contributions = np.array([term['contribution'] for term in out['native']['all_terms']])
    np.testing.assert_allclose(np.sum(contributions, axis=0) + out['native']['baseline'], out['native']['prediction'])
    errors = out["holdout_truth"] - out["holdout_prediction"]
    np.testing.assert_allclose(out["holdout"]["projected"]["mse"], np.square(errors).sum(axis=1).mean())
    assert out["search"]["unique_queries"] == out["search"]["evaluated_rows"]


def test_reference_cutoff_blocks_zero_marginal_predecessors():
    anchors = np.array(list(product([0, 1], repeat=3)))
    groups = [(0,), (1,), (2,)]

    def parity(rows):
        return np.prod(2 * rows - 1, axis=1)

    retained = run_search(anchors, groups, parity, epsilon=0, holdout=anchors)
    pruned = run_search(anchors, groups, parity, epsilon=0, reference_cutoff=True)
    assert retained["converged"] and retained["training"]["mse"] == 0
    assert retained["holdout"]["holdout_rows_already_queried_during_search"] == len(anchors)
    assert retained["support"][-1] == 7
    assert pruned["status"] == "frontier_exhausted" and pruned["training"]["mse"] == 1
    assert pruned["maximum_order"] == 1 and pruned["computed_nodes"] == 7


def test_budget_checks_label_partial_holdout_and_record_it_separately():
    anchors = np.array([[0, 1], [1, 0], [2, 2]])
    holdout = np.array([[4, 2], [6, 3]])

    def evaluate(rows):
        return rows[:, 0] * rows[:, 1]

    out = run_search(anchors, [(0,), (1,)], evaluate, holdout=holdout, max_holdout_queries=2)
    assert out["converged"]
    assert out["holdout"]["status"] == "query_budget"
    assert "r2" not in out["holdout"]
    assert out["holdout"]["checkpoints"][0]["evaluated_nodes"] == 1
    assert out["holdout"]["unique_queries"] == len(holdout)


def test_full_support_reconstructs_fresh_vector_outputs_and_shift_preserves_terms():
    anchors = np.array(list(product([0, 1], repeat=3)))
    heldout = np.array([[2, 1, 0], [1, 4, 1], [1, 2, 3]])
    groups = [(0,), (1,), (2,)]

    def evaluate(rows):
        a, b, c = rows.T.astype(np.float64)
        return np.column_stack((a * b * c + a * c, a + 2 * b * c))

    kwargs = dict(holdout=heldout, epsilon=.99, return_arrays=True, collect_details=True,
                  focus_indices=(0, 1), exhaustive=True)
    out = run_search(anchors, groups, evaluate, **kwargs)
    shifted = run_search(anchors, groups, lambda rows: evaluate(rows) + [4., -8.], **kwargs)

    assert out["status"] == "exhaustive" and out["exhaustive_complete"]
    assert sorted(out["support"]) == list(range(8))
    np.testing.assert_allclose(out["holdout_prediction"], evaluate(heldout))
    np.testing.assert_allclose(shifted["holdout_prediction"], out["holdout_prediction"] + [4., -8.])
    unshifted_terms = {term['mask']: term['contribution'] for term in out['native']['all_terms']}
    shifted_terms = {term['mask']: term['contribution'] for term in shifted['native']['all_terms']}
    assert unshifted_terms == shifted_terms


@pytest.mark.parametrize('exhaustive', (True, False))
def test_spill_matches_in_memory_search_and_heldout(tmp_path, exhaustive):
    rng = np.random.default_rng(42)
    anchors = rng.integers(0, 5, size=(9, 4))
    holdout = rng.integers(0, 5, size=(7, 4))
    groups = [(i,) for i in range(4)]

    def evaluate(rows):
        a, b, c, d = rows.T.astype(np.float32)
        return np.column_stack((a*b*c*d, a+d, b*c, a*c - b*d, c-d)) / np.float32(7)

    options = dict(holdout=holdout, epsilon=.01, reference_cutoff=not exhaustive, exhaustive=exhaustive,
                   collect_details=True, return_arrays=True, focus_indices=[2, 4], projection_indices=[2, 3])
    expected = run_search(anchors, groups, evaluate, **options)
    spill = run_search(anchors, groups, evaluate, **options, max_component_bytes=1, spill_directory=tmp_path)
    assert spill['status'] == expected['status']
    assert spill['support'] == expected['support']
    for split in ('anchor', 'holdout'):
        for field in ('truth', 'prediction'):
            np.testing.assert_array_equal(spill[f'{split}_{field}'], expected[f'{split}_{field}'])
    for key in ('training', 'orders', 'native'):
        assert spill[key] == expected[key]
    for key in ('orders', 'checkpoints', 'projected', 'r2', 'focused_outputs', 'unique_queries'):
        assert spill['holdout'][key] == expected['holdout'][key]
    assert [{k: v for k, v in row.items() if k != 'seconds'} for row in spill['trace']] == [
        {k: v for k, v in row.items() if k != 'seconds'} for row in expected['trace']]
    retained = len(spill['support']) - 1
    assert spill['component_spill']['search'] == dict(
        components=retained, arrays=retained*2, bytes=retained*2*len(anchors)*5*4)
    assert spill['component_spill']['holdout'] == dict(
        components=retained, arrays=retained, bytes=retained*len(holdout)*5*4)
    assert not list(tmp_path.iterdir())
    capped = run_search(anchors, groups, evaluate, **options, max_component_bytes=1)
    assert capped['status'] == 'memory_budget'


def test_spill_cleanup_when_progress_callback_raises(tmp_path):
    anchors = np.array([[0, 0], [1, 2], [4, 6]])

    def stop_after_spilling(event):
        if event['retained_nodes'] == 2:
            assert list(tmp_path.glob('*/0.bin'))
            raise RuntimeError('interrupted by consumer')

    with pytest.raises(RuntimeError, match='interrupted by consumer'):
        run_search(anchors, [(0,), (1,)], lambda rows: rows[:, 0] * rows[:, 1],
                   max_component_bytes=1, spill_directory=tmp_path, on_step=stop_after_spilling)
    assert not list(tmp_path.iterdir())
