import numpy as np
import pytest

from fair_kernel import kernel_orders, sampled_kernel

pytest.importorskip('shapiq')


@pytest.mark.parametrize('d', [1,2,4,6])
def test_shared_kernel_predicts_like_separate_pinned_fits_at_every_order(d):
    rng = np.random.default_rng(42)
    table = rng.dirichlet(np.ones(7),size=(2**d,2))
    probes = np.arange(2**d)
    result = kernel_orders(table,probes,seed=12)
    assert result['table_rows']==2**d
    assert list(result['by_order'])==list(range(1,d+1))
    elapsed = 0.
    for degree, data in result['by_order'].items():
        np.testing.assert_allclose(data['prediction'],data['standalone_prediction'],atol=5e-7,rtol=1e-6)
        assert data['max_abs_difference']<5e-7
        assert data['standalone_backend']=='shapiq.KernelSHAPIQ/shared-design'
        assert data['standalone_seconds']>=0
        assert elapsed<=data['shared_prefix_seconds']<=result['shared_seconds']
        elapsed=data['shared_prefix_seconds']
    np.testing.assert_allclose(result['by_order'][d]['prediction'],table,atol=1e-6,rtol=1e-6)


def test_pooled_lower_orders_are_not_raw_truncations_of_full_order_coefficients():
    # A pure four-way unanimity game transfers mass into the lower k-SII allocations.
    table=np.zeros((16,1,1))
    table[-1]=1.
    result=kernel_orders(table,[0,1,3,7,15],seed=9)
    first=result['by_order'][1]['prediction'][:,0,0]
    np.testing.assert_allclose(first,[0,.25,.5,.75,1.],atol=1e-6)
    for k,data in result['by_order'].items():
        assert data['prediction'][-1,0,0]==pytest.approx(1,abs=1e-6)
    calls=[]
    def game(bits):
        calls.extend(tuple(b) for b in bits)
        return table[np.asarray(bits,dtype=int)@(1<<np.arange(4))]
    _, info=sampled_kernel(game,4,1,[3,7],9,10)
    assert info['coalitions']<=10
    assert len(set(calls))==info['coalitions']


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        kernel_orders(np.zeros((7,3)),[0],9)
    with pytest.raises(ValueError):
        kernel_orders(np.zeros((4,3)),[4],9)


def test_each_output_agrees_with_its_own_official_scalar_shapiq_fit():
    import shapiq
    d=4
    rng=np.random.default_rng(16)
    table=rng.dirichlet(np.ones(3),size=(2**d,2))
    probes=np.array([0,2,3,7,9,13,15])
    ours=kernel_orders(table,probes,seed=6)
    for k in (1,3,4):
        for i,j in [(0,0),(0,2),(1,1)]:
            estimator=shapiq.KernelSHAPIQ(n=d,max_order=k,index='k-SII',random_state=6)
            interactions=estimator.approximate(budget=2**d,
                game=lambda b:table[np.asarray(b,dtype=int)@(1<<np.arange(d)),i,j])
            ref=[]
            for mask in probes:
                ref.append(sum(interactions[term] for term in estimator.interaction_lookup
                               if all(mask & (1<<p) for p in term)))
            np.testing.assert_allclose(ours['by_order'][k]['prediction'][:,i,j],ref,rtol=1e-6,atol=5e-7)


def test_progressive_sampled_kernel_queries_one_design_with_no_extra_replay_inputs():
    from compare_shap_sampled import coalition_ids
    from fair_kernel import progressive_sampled_kernel

    n=6
    rng=np.random.default_rng(42)
    values=rng.dirichlet(np.ones(7),size=(2**n,2))
    calls=[]
    def game(bits):
        ids=coalition_ids(bits)
        calls.append(ids)
        return values[ids]
    out=progressive_sampled_kernel(game,n,[0,1,7,31,63],512,40)
    assert len(calls)==1 and len(calls[0])==len(set(calls[0]))==out['coalitions']==40
    assert out['max_abs_difference']<5e-7
    assert out['verification_seconds']>=0
    assert list(out['by_order'])==list(range(1,n+1))


def test_unidentifiable_progressive_design_rejected_before_model_queries():
    from compare_shap import UnidentifiableDesign
    from fair_kernel import progressive_sampled_kernel
    def game(_):
        pytest.fail('A rank-deficient design must not consume any model inputs')
    with pytest.raises(UnidentifiableDesign) as err:
        progressive_sampled_kernel(game,6,[3,7],8,40)
    assert err.value.unidentifiable_order==3
    assert err.value.rank < err.value.required_rank==20
    assert err.value.budget==40


def test_progressive_lower_orders_against_pinned_native_on_same_maximum_order_sample():
    import shapiq
    from compare_shap_sampled import coalition_ids
    from fair_kernel import progressive_sampled_kernel

    n=6
    probes=[1,3,7,9,21,31,63]
    values=np.random.default_rng(16).dirichlet(np.ones(3),size=(2**n,2))
    design=[]
    def game(bits):
        design.extend(coalition_ids(bits))
        return values[design]
    out=progressive_sampled_kernel(game,n,probes,seed=512,budget=40)
    for k in range(1,n+1):
        for i,j in [(0,0),(1,2)]:
            # Give an actual order-k scalar estimator the identical upstream
            # max-order sampler while preserving its own order-k readout logic.
            est=shapiq.KernelSHAPIQ(n=n,max_order=k,index='k-SII',random_state=512)
            max_order_sampler=shapiq.KernelSHAPIQ(n=n,max_order=n,index='k-SII',random_state=512)
            est._sampler=max_order_sampler._sampler
            def same_design(bits):
                ids=coalition_ids(bits)
                assert ids==design
                return values[ids,i,j]
            coeff=est.approximate(budget=40,game=same_design)
            ref=[sum(coeff[term] for term in est.interaction_lookup if all(mask & (1<<p) for p in term))
                 for mask in probes]
            np.testing.assert_allclose(out['by_order'][k]['prediction'][:,i,j],ref,rtol=1e-6,atol=5e-7)


def test_failed_shared_check_preserves_independent_fit(monkeypatch):
    import fair_kernel
    original = fair_kernel._shared_orders
    def perturbed(*args):
        by_order, seconds, masks, values = original(*args)
        by_order[1]['prediction'] += .1
        return by_order, seconds, masks, values
    monkeypatch.setattr(fair_kernel,'_shared_orders',perturbed)
    table=np.array([.1,.4,.5,.9]).reshape(4,1,1)
    result=fair_kernel.kernel_orders(table,[0,3],13,strict=False)
    assert not result['by_order'][1]['shared_verified']
    assert result['by_order'][2]['shared_verified']
    np.testing.assert_allclose(result['by_order'][1]['standalone_prediction'][:,0,0],[.1,.9])
