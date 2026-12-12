import numpy as np

from frontier_methods import _decode_cube
from paper_diagnostics import choose, mobius, paid_prefixes, scheduled_coverage
from frontier_store import arrays, identity, save


def test_order_selection_is_blind_to_audit_and_respects_paid_limit():
    sample = dict(status='ok', queries=50, terms=2, order=1, val_r2=.96, local_r2=.12)
    high = dict(sample, queries=20, order=3, local_r2=1.)
    assert choose([sample,high],.95) == high
    assert choose([sample,high],.95,order_first=True) == sample
    assert choose([sample,high],.95,order_first=True,limit=49) == high
    assert choose([sample,high],.95,limit=19) is None


def test_prefix_uses_only_paid_coefficients_and_counts(tmp_path):
    masks = np.arange(8)
    coeff = np.array([[.3,.7],[.02,-.02],[.2,-.2]])
    support = np.array([0,2,7])
    cube = _decode_cube(3,support,coeff,'subset',.8)
    np.testing.assert_allclose(mobius(cube)[support],coeff)
    folder=tmp_path/'fits'
    arrays(folder/'run.npz',dict(support=support,coefficients=coeff))
    stop = dict(paid_count=2,cost=dict(queries=9),elapsed_seconds=.2)
    save(folder/'run-search.json',dict(threshold_stops={'.05':stop,'.01':dict(stop,paid_count=3,cost={'queries':17})}))
    row=dict(case='abc',intervention='deletion',split='evaluation',table='A',anchor_n=8,seed=0,
             timing_mode='metered_replay',budget=None,order=1,method='lattice',status='ok',
             terms=1,val_r2=.3,local_r2=.4,file='run',d=3)
    audit=dict(complete=True,m_local=masks,m_validation=masks,y_local=cube,y_validation=cube)
    check,a,b=list(paid_prefixes(tmp_path,[row],audit))
    assert check[1]['max_abs_error'] < 1e-14
    stops={r['epsilon']:r for _,r in (a,b)}
    assert (stops[.05]['queries'],stops[.05]['local_r2']) == (9,.4)
    assert (stops[.01]['queries'],stops[.01]['local_r2']) == (17,1)
    with_curves = list(paid_prefixes(tmp_path,[row],audit,with_compression=True))
    precise = next(r for kind,r in with_curves if kind=='stop' and r['epsilon']==.01)
    for curve in precise['curves'].values():
        assert curve[-1]['local_r2'] == 1


def test_coverage_counts_a_censored_fit_and_an_unattempted_job_separately():
    job = dict(method='lattice',table='B',order=None,budget=128,anchor_n=8,seed=0,variant='primary',timing_mode='cold')
    cases = [dict(case=s,intervention='attention',target_d=8) for s in ('a','b')]
    plan = dict(conditions=cases,jobs={c['case']+'--attention':[job] for c in cases})
    row, = scheduled_coverage(plan,{identity(('b','attention',job)):'FitLimit'})
    assert (row['scheduled'],row['committed'],row['status_FitLimit'],row['no_committed_result']) == (2,1,1,1)
