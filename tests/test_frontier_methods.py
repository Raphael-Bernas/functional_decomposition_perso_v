"""Independent checks of the local basis, estimators, costs and isolated proxy."""
from math import sqrt
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
from frontier_methods import fit_comparator, interpreto_sensitivities, product_coefficients


def test_exact_product_is_the_weighted_least_squares_optimum_and_inverse():
    n, p = 5, .8
    rng = np.random.default_rng(128)
    values = rng.normal(size=(1 << n, 3))
    masks = np.arange(1 << n)
    bits = ((masks[:,None] >> np.arange(n)) & 1)
    probabilities = np.prod(np.where(bits, p, 1-p), axis=1)
    coeff = product_coefficients(values, p)
    one_bit = (bits-p)/sqrt(p*(1-p))
    phi = np.column_stack([np.prod(one_bit[:,row.astype(bool)], axis=1) for row in bits])
    np.testing.assert_allclose(phi.T @ (probabilities[:,None]*values), coeff, atol=1e-14)
    np.testing.assert_allclose(phi @ coeff, values, atol=2e-14)
    for r in range(1, n+1):
        fit = fit_comparator('sobol', n, r, lambda rows: values[rows], p=p)
        pred = fit.predict(masks)
        np.testing.assert_allclose(pred, phi[:,fit.support] @ coeff[fit.support], atol=2e-14)
        residual = ((pred-values)**2*probabilities[:,None]).sum()
        variance = ((values-coeff[0])**2*probabilities[:,None]).sum()
        assert fit.info['sobol']['best_degree_relative_error'][r] == pytest.approx(residual/variance)
        np.testing.assert_allclose(fit.subset([]).predict([0,31]), np.repeat(coeff[:1], 2, axis=0))


def test_product_mc_constant_unbiased_and_reproducible_cost():
    d=5
    value=np.arange(3)[None]
    for b in (3, 16, 32):
        used=[]
        def game(m):
            used.extend(m)
            return np.repeat(value,len(m),axis=0)
        x=fit_comparator('sobol',d,3,game,budget=b,seed=91)
        np.testing.assert_allclose(x.predict(range(32)),np.repeat(value,32,axis=0),atol=1e-15)
        assert len(set(used)) <= b
        if b >= d+1:
            assert len(set(used)) == b


@pytest.mark.parametrize('method,index',[('exact_ksii','k-SII'),('faithful','FSII')])
def test_exact_reference_agrees_with_official_index_and_common_basis(method,index):
    shapiq=pytest.importorskip('shapiq')
    d=5
    values=np.random.default_rng(51).normal(size=(1 << d,2))
    ref=shapiq.ExactComputer(lambda bits: values[bits @ (1 << np.arange(d)),0],n_players=d)
    for order in range(1,d+1):
        x=fit_comparator(method,d,order,lambda m:values[m]); expected=ref(index=index,order=order)
        for i,m in enumerate(x.support):
            group=tuple(j for j in range(d) if m & (1 << j))
            assert x.coefficients[i,0] == pytest.approx(expected[group], abs=3e-6)
        np.testing.assert_allclose(x.common_basis().predict(range(32)),x.predict(range(32)),atol=5e-14)
        if order==d:
            np.testing.assert_allclose(x.predict(range(32)),values,atol=1e-13)


@pytest.mark.parametrize('method,klass', [('svarm','SVARMIQ'),('kernel','KernelSHAPIQ'),('faithful','RegressionFSII')])
@pytest.mark.parametrize('budget',[26,32])
def test_native_sample_and_all_outputs_match_official_scalar_calls(method,klass,budget):
    shapiq=pytest.importorskip('shapiq')
    d,r,seed=5,2,63
    y=np.random.default_rng(55).normal(size=(32,3)); calls=[]
    def game(m):
        calls.extend(m); return y[m]
    fit=fit_comparator(method,d,r,game,budget=budget,seed=seed)
    assert len(set(calls))==budget
    for channel in (0,2):
        kwargs={} if method=='faithful' else {'index':'k-SII'}
        direct=getattr(shapiq,klass)(n=d,max_order=r,random_state=seed,**kwargs).approximate(
            budget,lambda bits:y[bits @ (1 << np.arange(d)),channel])
        official=np.array([direct[tuple(j for j in range(d) if m & (1<<j))] for m in fit.support])
        np.testing.assert_allclose(fit.coefficients[:,channel],official,rtol=3e-6,atol=2e-6)


def test_proxy_adapter_uses_one_official_design_and_matches_public_api():
    from frontier_proxy import _interpreter
    try: python=_interpreter()
    except FileNotFoundError: pytest.skip('External ProxySHAP environment is optional')
    d,order,seed,budget=4,2,7,12
    y=np.arange(16)**1.5
    calls=[]
    def game(m):
        calls.extend(m); return np.column_stack((y[m],-y[m]))
    fit=fit_comparator('proxyshap',d,order,game,budget=budget,seed=seed)
    assert len(calls)==len(set(calls))==budget and fit.info['fitted_scalar_models']==2
    # Verify an independent invocation of public ProxySHAP.approximate, including
    # its baseline correction and the individual target channels' support.
    source="""
import numpy as np
from shapiq.approximator import ProxySHAP
from xgboost import XGBRegressor
d=4; y=np.arange(16)**1.5
proxy=ProxySHAP(d,max_order=2,index='k-SII',proxy_model=XGBRegressor(n_jobs=1,random_state=7),random_state=7)
r=proxy.approximate(12,lambda bits:y[bits @ (1<<np.arange(d))]); print(' '.join(str(r[tuple(j for j in range(d) if m & (1<<j))]) for m in range(16)))
"""
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    if sys.platform=='darwin':
        lib=next((python.parent.parent/'lib').glob('python*/site-packages/sklearn/.dylibs/libomp.dylib'),None)
        if lib: env['DYLD_LIBRARY_PATH']=str(lib.parent)
    scalar=subprocess.check_output([str(python),'-c',source],env=env,text=True)
    expected=np.fromstring(scalar.strip(),sep=' ')
    coeff=np.zeros(16); coeff[fit.support]=fit.coefficients[:,0]
    np.testing.assert_allclose(coeff,expected,rtol=1e-11,atol=1e-11)
    assert fit.raw_predict([0,4]).shape==(2,2)


def test_paid_interpreto_ranking_identifies_first_bit():
    path=os.getenv('INTERPRETO_WHEEL')
    if not path or not Path(path).exists(): pytest.skip('Requires the official Interpreto wheel')
    used=[]
    def game(masks):
        used.extend(masks); y=(np.asarray(masks)&1).astype(float);return np.c_[y,2*y]
    r=interpreto_sensitivities(game,3,samples=32,p=.8,wheel=path)
    assert len(set(used)) == r['coalitions'] and r['design_rows']==160
    assert np.argmax(r['vector']['total']) == 0
    assert r['vector']['total'][1:] == [0,0]
