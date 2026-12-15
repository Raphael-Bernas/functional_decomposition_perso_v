import numpy as np
import pytest

from updated_search_engine import search_path
from updated_search_fit import fit_seed, reconstruct


def test_reconstruction_uses_opposite_masks_and_intercept():
    terms = np.array([0, 1, 4, 5])
    coef = np.array([[.4], [.2], [-.1], [.03]])
    masks = np.arange(8)[:, None]
    oracle = ((masks & terms) == terms) @ coef
    for reverse in (False, True):
        got = reconstruct(terms, coef, np.array([.7]), 8, reverse)
        np.testing.assert_allclose(got, oracle[::-1] if reverse else oracle)
        np.testing.assert_allclose(reconstruct([], [], np.array([.7]), 8, reverse), .7)


def test_one_valid_donor_at_index_zero_contributes_and_vin_prices_screening():
    a = [7, 0, 0, 0]
    ids = np.arange(8)
    y = (np.array([m.bit_count() for m in ids]) == 3).astype(float)
    parent = search_path(y, ids, a, 'adaptive_new')
    vin = search_path(y, ids, a, 'adaptive_vin')
    assert parent.centered[parent.support.tolist().index(1), 0] == -1.
    assert vin.checkpoints[1].computed == 3 and vin.checkpoints[1].n_terms == 2
    for p in (parent, vin):
        assert len(set(p.paid_ids)) == len(p.paid_ids)
        assert p.checkpoints[-1].loss == pytest.approx(0, abs=1e-14)


def test_same_grid_multiple_budgets_two_readouts_and_unselected_queries():
    rng = np.random.default_rng(108)
    ids = np.arange(256)
    ids[1] = ids[0]  # two logical deletes can yield exactly the same physical prompt
    y = rng.dirichlet(np.ones(3), size=256)[ids]
    a = np.array([255, 0, 13, 57, 91, 77, 93, 2])
    val = rng.choice(256, size=128)
    fits, native, traces = fit_seed(y, ids, a, val, 'toy', 1)
    assert len(fits) == 32 and len(native) == 12
    assert {r['method'] for r in fits} == {'parent_centered','parent_original','vin_centered','vin_original'}
    for label, t in traces.items():
        cp = t['checkpoints']
        for row in (r for r in fits if r['method'].startswith(label+'_')):
            costs = [len(set(ids[val]) | set(t['paid_ids'][:c['fit_queries']])) for c in cp]
            assert row['queries'] == max([1] + [n for n in costs if n <= row['budget']])
            assert row['selected_queries'] <= row['queries'] <= row['budget']
            assert row['terms_per_evaluation'] == row['nonzero']/row['queries']
            if row['queries'] == 1:
                assert row['nonzero'] == 0
            assert np.isfinite(row['audit_r2'])
    assert all(r['local_tv'] >= 0 for r in native)
