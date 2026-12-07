"""Small exact references and wide-selector regression tests for the scaling engines."""
import random

import numpy as np
import pytest

from compare_shap_sampled import coalition_ids
from scaling_methods import METHODS, coalition_budget, fit, selector_bits


def test_wide_anchored_coefficients_and_no_dense_grid():
    assert [coalition_budget(g) for g in (8,63,64,128)] == [1024,1024,2048,2048]
    d = 128
    pair = (1 << 64) | (1 << 127)
    probes = [0, (1 << 63), 1 << 64, 1 << 127, pair, (1 << 128)-1]
    assert coalition_ids(selector_bits(probes, d)) == probes
    queried = []

    def game(bits):
        queried.extend(coalition_ids(bits))
        a, b = bits[:, 64].astype(float), bits[:, 127].astype(float)
        return (.5+.1*a-.2*b+.4*a*b)[:, None, None]

    sup = [0] + [1 << i for i in range(d)] + [pair]
    yhat, info = fit('lattice', 2, d, game, lambda k:dict(status='epsilon',support=sup),
                     probes, output_shape=(1,1))
    assert set(queried) == set(sup)
    np.testing.assert_allclose(yhat, game(selector_bits(probes, d)))
    assert info['terms_count'] == 129
    assert {tuple(t['groups']) for t in info['local_terms']} == {(64,), (127,), (64,127)}
    for method in set(METHODS)-{'lattice','spex'}:
        yhat, info = fit(method, 5, d, lambda _:pytest.fail('must decline before model calls'),
                         None, probes)
        assert yhat is None and info['status'] in {'rank_budget','memory_limit','exact_grid_limit'}


def test_sobol_timing_and_truncation():
    def game(x):
        return ((2*x[:,0]-1)*(2*x[:,1]-1)).astype(float)[:,None,None]
    probes = list(range(8))
    first, info = fit('sobol',1,3,game,None,probes,output_shape=(1,1))
    second, _ = fit('sobol',2,3,game,None,probes,output_shape=(1,1))
    np.testing.assert_allclose(first,0)
    np.testing.assert_allclose(second,game(selector_bits(probes,3)))
    for key in ('full_table_seconds','transform_seconds','truncation_seconds'):
        assert info[key] >= 0


@pytest.mark.parametrize('d,r,budget', [(6,3,61),(64,1,160),(128,1,256)])
def test_shapiq_mc_against_native_for_all_vector_channels(d,r,budget):
    shapiq = pytest.importorskip('shapiq')
    seed = 12
    probe = [0, 1, 1 << (d-1), (1 << d)-1]
    def game(bits):
        a,b = bits[:,0].astype(float), bits[:,-1].astype(float)
        return np.stack((.1+.2*a-.05*b+a*b,.9-.4*b+.15*a*b),axis=1)[:,None,:]

    yhat, info = fit('shapiq_mc',r,d,game,None,probe,budget=budget,seed=seed,output_shape=(1,2))
    assert info['status'] == 'ok'
    for channel in range(2):
        direct = shapiq.SHAPIQ(n=d,max_order=r,index='k-SII',random_state=seed)
        ref = direct.approximate(budget,lambda x:game(x)[:,0,channel])
        expected = [sum(ref[g] for g in ref.interaction_lookup if all(mask & (1<<i) for i in g))
                    for mask in probe]
        np.testing.assert_allclose(yhat[:,0,channel],expected,atol=2e-7)


def test_spex_matches_two_independent_native_scalar_decodes_and_preserves_rng():
    shapiq = pytest.importorskip('shapiq')
    d, r, seed, budget = 8, 2, 448, 1024
    probes = [0,2,1 << 6, 1 << 7,(1<<d)-1]
    def game(x):
        a,b=x[:,1].astype(float),x[:,6].astype(float)
        return np.stack((.64+.1*a-.21*a*b,.29+.3*b-.08*x[:,7]),axis=1)[:,None,:]
    np_state, py_state = np.random.get_state(),random.getstate()
    called = []
    def tracked(bits):
        called.extend(coalition_ids(bits))
        return game(bits)
    try:
        yhat, info = fit('spex',r,d,tracked,None,probes,seed=seed,budget=budget,output_shape=(1,2))
        assert np.array_equal(np_state[1], np.random.get_state()[1]) and random.getstate()==py_state
        assert info['effective_degree'] == r and info['status']=='ok'
        assert len(called) == len(set(called)) == info['coalitions_requested']
        for j in range(2):
            np.random.seed(seed)
            random.seed(seed)
            est=shapiq.SPEX(n=d,index='FSII',max_order=r,degree_parameter=r,random_state=seed)
            ref=est.approximate(budget,lambda x:game(x)[:,0,j])
            predicted = [sum(ref[g] for g in ref.interaction_lookup if all(mask & (1<<int(i)) for i in g))
                         for mask in probes]
            np.testing.assert_allclose(yhat[:,0,j], predicted, atol=1e-8)
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def test_spex_positions_above_64_and_effective_order():
    pytest.importorskip('shapiq')
    d = 128
    active = [9,64,82,101,127]
    def game(bits):
        return (.5 + .18*(1-2*(bits[:,active].sum(axis=1)%2)))[:,None,None]
    probes = [0, 1 << 127, 1 << 64, (1<<127)|(1<<64)]
    yhat, info = fit('spex', 5, d, game, None, probes, seed=39, budget=2048, output_shape=(1,1))
    assert yhat.shape == (4,1,1) and info['effective_degree'] == 5
    assert any(term['groups']==active for term in info['local_terms'])
    assert info['raw_transform_queries'] <= 2048
    np.testing.assert_allclose(yhat, game(selector_bits(probes, d)), atol=1e-8)


def test_spex_reconstructs_129_distinct_probabilities_at_128_positions():
    pytest.importorskip('shapiq')
    d = 128
    base = np.linspace(.9, 1.1, 129)
    base /= base.sum()
    slope = np.linspace(-.001, .001, 129)

    def game(bits):
        a,b = bits[:,127].astype(float),bits[:,64].astype(float)
        return (base+(.50*a-.35*b+1.25*a*b)[:,None]*slope)[:,None,:]

    probes = coalition_ids(np.random.default_rng(42).integers(0,2,(32,d))) + [0,(1<<d)-1]
    truth = game(selector_bits(probes, d))
    predicted, row = fit('spex',5,d,game,None,probes,seed=39,budget=2048,output_shape=(1,129))
    assert row['effective_degree'] == 5
    assert predicted.shape == truth.shape
    assert np.abs(predicted-truth).max() < .0001
    assert 1-np.square(predicted-truth).sum()/np.square(truth-truth.mean(axis=0)).sum() > .99


def test_solver_failure_is_censored_but_invalid_game_is_rejected(monkeypatch):
    def search(_):
        return dict(status='epsilon',support=[0,1])
    def broken_solver(*_):
        raise np.linalg.LinAlgError('failed factorization')
    monkeypatch.setattr('scaling_methods._decode', broken_solver)
    pred, row = fit('lattice',1,1,lambda b:b[:,None,:],search,[0,1],output_shape=(1,1))
    assert pred is None and row['status']=='numeric_limit'
    with pytest.raises(ValueError,match='nonfinite'):
        fit('lattice',1,1,lambda b:np.full((len(b),1,1),np.nan),search,[0,1],output_shape=(1,1))
