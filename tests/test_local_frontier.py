"""Numerical, isolation and restart checks for the pilot's main claims."""
from pathlib import Path
import sqlite3
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from frontier_analysis import Audits, loss, probes, product_transform, truth_floor
from frontier_protocol import conditions, specifications
from frontier_store import Records, Responses
from frontier_methods import fit_comparator


def test_native_endpoint_can_be_perfect_with_bad_neighborhood():
    d=3
    table = np.zeros((8,2))
    table[:,1]=1; table[7]=[1,0]
    masks,weights=probes(d,45,True)
    y={k:table[ids] for k,ids in masks.items()}
    audits=Audits(d,masks,y,weights)
    exact1=fit_comparator('exact_ksii',d,1,lambda ids: table[ids])
    s=audits.score(exact1.support,exact1.coefficients,'subset',complete=True)
    assert s['endpoint_sse']<1e-20 and s['local_r2']<.5
    assert s['compression'][0]['terms']==0
    assert s['common_compression'][-1]['local_r2']==pytest.approx(s['local_r2'])


def test_weighted_degree_bound_and_exact_shell_errors():
    d=5
    masks,w=probes(d,13,True)
    # A pure fifth-order product under Bernoulli(.8) has no lower-order signal.
    phi=np.prod(np.where((np.arange(32)[:,None]>>np.arange(d))&1, .5,-2.),axis=1)
    table=np.c_[.5+phi/64,.5-phi/64]
    bounds=truth_floor(table,d)
    assert bounds['4']==pytest.approx(1) and bounds['5']==pytest.approx(0)
    coeff=product_transform(table,d)
    gx=Audits(d,masks,{n:table[ids] for n,ids in masks.items()},w)
    result=gx.score(np.arange(32), coeff, 'product', complete=True)
    assert result['local_r2']==pytest.approx(1)
    assert result['edit2_sse']<1e-28
    assert loss(table*0,table*0)['r2'] is None


def test_outcome_blind_plan_reserves_degree_ten_and_all_operators():
    cases=[dict(id=f'{d}_{i}',target_d=d,split='development' if i==0 else 'evaluation')
           for i in range(4) for d in (6,8,10,12)]
    jobs=conditions(cases)
    assert len(set((x['case'], x['intervention']) for x in jobs))==84
    assert {x['split'] for x in jobs if x['exact_ten']}=={'evaluation','development'}
    cond=next(x for x in jobs if x['exact_ten'])
    plan=list(specifications(10,cond,'frontiers'))
    for method in ('kernel','svarm','faithful','sobol','proxyshap'):
        assert set(x['order'] for x in plan if x['table']=='B' and x['method']==method)==set(range(1,11))
    assert {x['budget'] for x in plan if x['table']=='B'}=={16,32,64,128,256,512,1024}


def test_persistence_never_changes_paid_cost_or_duplicates_records(tmp_path):
    p=tmp_path/'response.sqlite'
    a=Responses(p); a[b'ab']=np.array([.3,.8]); a.close()
    b=Responses(p); np.testing.assert_array_equal(b[b'ab'],[.3,.8]); b.close()
    f=tmp_path/'results.sqlite'; r=Records(f)
    r.commit('same',[{'x':1}]); r.db.close()
    r=Records(f); assert r.finished('same')
    r.commit('same',[{'x':1}]);r.db.close()
    assert sqlite3.connect(f).execute('SELECT count(*) FROM fits').fetchone()==(1,)


def test_paid_audits_share_no_outputs_across_method_budgets(tmp_path):
    from types import SimpleNamespace
    from frontier_games import FrontierGame
    from frontier_fit import fit_one
    class Tiny(FrontierGame):
        def evaluate_physical(self,rows):
            # Two active probabilities in 129 outputs and two option probabilities.
            prob=(np.sum(rows,axis=1)%11+1)/13.
            out=np.zeros((len(rows),131))
            out[:,0],out[:,1]=prob,1-prob
            out[:,129:]=out[:,:2]
            return out
    a=np.array([[8,1,2,3,7],[8,-1,-1,-1,7],[8,1,-1,-1,7],[8,-1,2,3,7]])
    case=dict(id='test',correct=0,passage_id='doc',split='evaluation')
    oracle=SimpleNamespace(model=SimpleNamespace(device='cpu'),native=dict(constrained_correct=False))
    g=Tiny(SimpleNamespace(batch_size=2,model=SimpleNamespace(bos_token_id=None)),case,'deletion',
           (1,2,3),a,a,oracle,dict(d=3,L_raw=5,evidence_positions=[],offsets=[]),{})
    probeset,w=probes(3,2026,True)
    repeated={}
    label_meter=g.meter(shared=repeated)
    y={k:g.values(m,label_meter) for k,m in probeset.items()}
    audits=Audits(3,probeset,y,w)
    job=dict(method='sobol',table='A',order=3,budget=None,anchor_n=4,seed=0,
             timing_mode='metered_replay',variant='primary')
    def fit(mode,method):
        return fit_one(g,audits,8,repeated,dict(job,timing_mode=mode,method=method),tmp_path,
                       lambda:None, mode+'-'+method,60)[0]
    for method in ('sobol','lattice'):
        replay,cold=fit('metered_replay',method),fit('cold',method)
        assert replay['queries']==cold['queries'] and replay['model_rows']==0
        assert cold['model_rows']-cold['padded_rows']==cold['queries']
        np.testing.assert_allclose(replay['local_r2'],cold['local_r2'],rtol=0,atol=1e-12)
    assert fit('metered_replay','sobol')['local_r2']==pytest.approx(1)
