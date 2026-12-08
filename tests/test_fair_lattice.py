from itertools import product
from time import monotonic

import numpy as np
import pytest

from compare_game import DonorGame
from fair_lattice import fit_lattice, readouts
from fair_oracle import FairRowOracle
from lattice import run_search, submasks
from scaling_eval import bits


def bank(seed, dtype):
    rng = np.random.default_rng(seed)
    anchors = rng.integers(0, 3, size=(7, 6), dtype=np.int64)
    recipients = rng.integers(0, 3, size=(4, 6), dtype=np.int64)
    # Duplicate donors, equal coordinates and grouped positions exercise multiplicities.
    anchors[3] = anchors[1]
    anchors[:, 4] = recipients[:, 4] = 4
    groups = [(0,), (1, 2), (3,), (5,)]
    lut = rng.normal(size=(3**5, 6)).astype(dtype)
    def evaluate(rows):
        return lut[rows[:, [0,1,2,3,5]] @ (3**np.arange(5))]
    return anchors, recipients, groups, evaluate


@pytest.mark.parametrize('seed', [1,11,101])
@pytest.mark.parametrize('dtype', [np.float32,np.float64])
@pytest.mark.parametrize('gate', [False, True])
def test_unbounded_search_and_prediction_match_reference(seed, dtype, gate):
    a,x,g,e = bank(seed,dtype)
    probes = list(range(16))
    reference = run_search(a,g,e,max_nodes=None,max_order=None,max_component_bytes=None,
                           batch_siblings=True,reference_cutoff=gate,support_only=True)
    predicted, info = fit_lattice(a,x,g,e,probes,reference_cutoff=gate,include_coefficients=True)
    assert info['support'] == reference['support']
    assert info['status'] == reference['status']
    assert info['anchor_mse'] == reference['anchor_mse']
    assert info['expanded_nodes'] == reference['expanded_nodes']
    assert [(v['mask'],v['retained'],v['energy'],v['potential'],v['anchor_mse']) for v in info['visits']] == [
        (v['mask'],v['retained'],v['energy'],v['potential'],v['mse']) for v in reference['trace'][1:]]
    values = DonorGame(a,x,g,e)(bits(info['support'],len(g)))
    coeff = {}
    for mask, value in zip(info['support'], values):
        for lower in submasks(mask, proper=True):
            value -= coeff[lower]
        coeff[mask] = value
    np.testing.assert_array_equal(info['coefficients'],np.stack(list(coeff.values())))
    for order, fitted in predicted.items():
        expected = np.stack([sum(c for m,c in coeff.items() if m & p == m and m.bit_count() <= order)
                             for p in probes])
        np.testing.assert_allclose(fitted,expected,rtol=0,atol=2e-14)
    assert info['paid_blocks'][-1]['paid_count'] == len(info['support'])
    for mark in info['milestones']:
        if 'first_paid_seconds' in mark:
            assert mark['first_explored_seconds'] <= mark['first_computed_seconds'] <= mark['first_paid_seconds']


def test_orthogonal_projection_exact_and_sobol_totals_for_pure_two_word_interaction():
    # m1*m2 = (1+y1+y2+y1*y2)/4. Each first Sobol index is 1/3 and each total 2/3.
    c = np.zeros((4,2,1))
    c[3,0] = 1.
    c[0,1] = 7.
    out = readouts([0,1,2,3],c,[0,1,2,3],2,orders=[0,1,2])
    np.testing.assert_allclose(out['canonical'][1][:,0,0],0.)
    np.testing.assert_allclose(out['projected'][1][:,0,0],[-.25,.25,.25,.75])
    np.testing.assert_allclose(out['projected'][2],out['canonical'][2])
    np.testing.assert_allclose(out['ksii'][1][:,0,0],[0.,.5,.5,1.])
    np.testing.assert_allclose(out['ksii'][2],out['canonical'][2])
    np.testing.assert_allclose(out['sobol_first'][0],1/3)
    np.testing.assert_allclose(out['sobol_total'][0],2/3)
    assert np.isnan(out['sobol_total'][1]).all()
    np.testing.assert_allclose(out['selector_variance'],[3/16,0.])


@pytest.mark.parametrize('d', [4,6])
def test_ksii_of_fitted_surrogate_agrees_with_pinned_official_scalar_kernel(d):
    shapiq = pytest.importorskip('shapiq')
    rng = np.random.default_rng(900+d)
    probes = np.arange(1<<d)
    # A sparse, downward-closed surrogate with overlapping high-order sets.
    support = sorted(set(submasks((1<<(d-1))-1)) | set(submasks(3 | (1<<(d-1)))))
    c = rng.normal(0,.04,size=(len(support),2,3))
    cube = np.stack([sum(c[i] for i,s in enumerate(support) if m&s==s) for m in probes])
    result = readouts(support,c,probes,d,orders=range(1,d+1))
    for r in range(1,d+1):
        np.testing.assert_allclose(result['ksii'][r][[0,-1]],cube[[0,-1]],rtol=0,atol=2e-14)
        for recipient,channel in [(0,2),(1,0)]:
            estimator = shapiq.KernelSHAPIQ(n=d,max_order=r,index='k-SII',random_state=8)
            iv = estimator.approximate(budget=1<<d,game=lambda b: cube[
                np.asarray(b,dtype=int) @ (1<<np.arange(d)),recipient,channel])
            official = [sum(iv[t] for t in estimator.interaction_lookup if all(m&(1<<i) for i in t))
                        for m in probes]
            np.testing.assert_allclose(result['ksii'][r][:,recipient,channel],official,rtol=1e-6,atol=5e-7)
    np.testing.assert_allclose(result['ksii'][d],cube,rtol=0,atol=2e-14)


def test_pooled_callback_is_valid_and_interrupt_returns_paid_terms():
    a,x,g,raw = bank(22,np.float64)
    paying = []
    terms = []
    def evaluate(rows):
        if len(paying)>=2:
            raise TimeoutError('global elapsed budget')
        return raw(rows)
    def write(masks, values, event):
        paying.append(tuple(masks))
        terms.extend(values.copy())
        assert event['paid_count']==len(terms)
    curves,info = fit_lattice(a,x,g,evaluate,[3,15],on_checkpoint=write,include_coefficients=True)
    assert info['status']=='deadline'
    assert info['complete_singletons']
    assert info['support']==[0,1,2,4,8]
    np.testing.assert_array_equal(info['coefficients'],terms)
    np.testing.assert_allclose(curves[1][0],terms[0]+terms[1]+terms[2])


def test_already_expired_and_naturally_exhausted_have_different_status():
    a,x,g,e = bank(1,np.float64)
    curves,info=fit_lattice(a,x,g,e,[1],deadline=monotonic()-1.)
    assert info['status']=='deadline' and not curves and not info['complete_singletons']
    # Pure three-way parity has zero lower-order row energy under balanced anchors.
    a = np.array(list(product([0,1],repeat=3)))
    parity = lambda rows: ((-1.)**rows.sum(axis=1))[:,None]
    _,info = fit_lattice(a,a,[(0,),(1,),(2,)],parity,[7])
    assert info['status']=='frontier_exhausted' and not info['converged']
    _,no_gate = fit_lattice(a,a,[(0,),(1,),(2,)],parity,[7],reference_cutoff=False)
    assert no_gate['status']=='epsilon' and no_gate['max_order']==3


def test_arbitrary_width_masks_and_empty_probe_list():
    support = [0,1<<127]
    coeff = np.array([4.,2.])[:,None,None]
    out = readouts(support, coeff, [0,1<<127], 128)
    np.testing.assert_allclose(out['projected'][1][:,0,0],[4.,6.])
    np.testing.assert_array_equal(np.flatnonzero(out['sobol_total'][0]),[127])
    assert readouts(support,coeff,[],128)['canonical'][1].shape==(0,1,1)


def test_fixed_columns_and_bad_dimension_are_rejected():
    a,x,g,e = bank(2,np.float64)
    x[:,4] = -1
    with pytest.raises(ValueError,match='fixed token'):
        fit_lattice(a,x,g,e,[3])
    with pytest.raises(ValueError,match='lower subsets'):
        readouts([0,3],np.ones((2,1,2)),[0,1],2)


def test_cache_filtering_before_batching_keeps_inputs_and_reduces_forwards():
    a,x,g,e = bank(22,np.float32)
    class Model:
        cache = {}
        def counters(self):
            return {}
        def evaluate(self, target, points):
            return e(points)
    old, new = (FairRowOracle(Model(), 4) for _ in range(2))
    frozen = run_search(a,g,old,max_nodes=None,batch_size=4,batch_siblings=True,
                        reference_cutoff=True,support_only=True)
    DonorGame(a,x,g,old)(bits(frozen['support'],len(g)))
    _,active = fit_lattice(a,x,g,new,[0],batch_size=4)
    assert frozen['support'] == active['support']
    assert set(new.table) == set(old.table)
    assert new.batches < old.batches
