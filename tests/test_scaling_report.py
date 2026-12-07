import csv
import json

import numpy as np
from scaling_report import collect, paired, report, summaries, threshold_table


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


def fixture(root):
    jobs=[{'case_id':name,'task':'multirc','passage_id':name,'target_d':8,
           'specs':[['all','mask','position','standard'],['matched','coherent','syntax','standard']]}
          for name in ('case1','case2')]
    put(root/'plan.json',dict(model='qwen',config=dict(methods=['lattice','spex']),jobs=jobs))
    for job in jobs:
        case=job['case_id']; base=root/'cases'/case
        put(base/'native.json',dict(constrained_correct=case=='case1', text='cat dog',
                                   offsets=[[0,3],[4,7]],passage_positions=[0,1],evidence_positions=[0]))
        put(base/'native_interpreto.json',dict(status='ok',runtime_seconds=.8,indices={'first':[.8,.1],'total':[.9,.2]},
                                             evidence={}))
        folder=base/'all--mask--position--standard'
        put(folder/'condition.json',dict(status='ok',d=2,L=8,d_prime=2,groups=[[0],[1]],setup_seconds=1,
                                       setup_cost={'model_rows':10},native_correct=case=='case1'))
        for method,r,score in [('lattice',1,.8),('spex',1,.7),('lattice',2,.96)]:
            put(folder/f'{method}-{r}.json',dict(status='ok',seconds=2,terms_count=2,group_scores=[1,.5],
                cost={'model_rows':100,'model_batches':5},scores={'fresh':{'r2':score,'total_variation':.05},
                    'edited_correct':{'recipients':2,'scores':{'r2':.92,'total_variation':.02}},
                    'edited_wrong':{'recipients':2,'scores':{'r2':.8,'total_variation':.09}}},
                hybrid_correctness={'correct':{'count':9,'scores':{'r2':.62}},
                                    'wrong':{'count':3,'scores':{'r2':.37}}},
                span_removal={'width':1,'highlight_positions':[0],'removal_delta':.02,'random_removal_delta':.08}))
        if case=='case1':
            put(folder/'spex-2.json',dict(status='memory_limit',seconds=.001))
            put(base/'matched--coherent--syntax--standard'/'condition.json',dict(status='no_groups',d=2,L=8,d_prime=0))
    return jobs


def test_known_eligibility_and_passage_pairing(tmp_path):
    fixture(tmp_path)
    conditions,rows,evidence,native,native_idx=collect(tmp_path)
    assert len(conditions)==4 and len(rows)==10
    assert {r['status'] for r in conditions}=={'ok','no_groups','pending'}
    assert sum(r['method'].startswith('interpreto_native_') for r in evidence)==4
    c=next(r for r in summaries(rows) if r['view']=='all_token_position' and r['method']=='spex' and r['order']==2)
    assert (c['eligible'],c['attempted'],c['completed'])==(2,1,0)
    pairs=next(r for r in paired(rows) if r['view']=='all_token_position' and r['metric']=='fresh_r2')
    assert pairs['pairs']==pairs['passages']==2
    assert np.isclose(pairs['estimate'],.1) and np.isclose(pairs['ci_high'],.1)
    t=next(r for r in threshold_table(rows) if r['method']=='lattice' and r['threshold']==.95)
    assert t['hits']==2 and t['fastest_tested_seconds_if_hit']==3.
    t=next(r for r in threshold_table(rows) if r['method']=='spex' and r['threshold']==.95)
    assert t['resolved']==1 and t['eligible']==2 and t['hits']==0


def test_report_outputs(tmp_path):
    fixture(tmp_path)
    out=report(tmp_path)
    assert json.loads((out/'counts.json').read_text())['eligible_method_orders']==10
    assert all((out/name).stat().st_size>100 for name in ('fit_coverage.csv','all_token_position_fresh_r2.png',
               'evidence_examples.html','correctness_and_fidelity.png','evidence_alignment.png'))
    with (out/'correctness_and_fidelity.csv').open() as f:
        assert any(r['unit']=='hybrid' and r['correct']=='True' and float(r['fresh_r2'])==.62 for r in csv.DictReader(f) if r['fresh_r2'])
    with (out/'evidence_disagreements.csv').open() as f:
        assert {r['case_id'] for r in csv.DictReader(f)}=={'case1','case2'}


def test_backfill_recovers_original_prompt_from_arrays_without_touching_run(tmp_path):
    fixture(tmp_path)
    folder=tmp_path/'cases/case1/all--mask--position--standard'
    truth=np.zeros((4,2,129))
    truth[:,:,0]=np.linspace(.2,.8,4)[:,None]
    truth[:,:,-1]=1-truth[:,:,0]
    np.savez(folder/'truth.npz',fit=truth,fresh=truth)
    np.savez(folder/'lattice-1-pred.npz',prediction=truth)
    record=folder/'lattice-1.json'
    before=record.read_bytes()
    _,rows,*_=collect(tmp_path)
    row=next(r for r in rows if r['case_id']=='case1' and r['method']=='lattice' and r['order']==1)
    assert row['original_fresh_r2']==1 and row['original_endpoint_total_variation']==0
    assert row['fresh_r2']==.8 and row['original_endpoint_r2'] is None
    assert before==record.read_bytes()


def test_faster_within_fidelity_is_symmetric_and_counts_missing(tmp_path):
    from scaling_report import paired_cost_fidelity
    fixture(tmp_path)
    _,rows,*_=collect(tmp_path)
    for r in rows:
        if r['order']==1 and r['method']=='spex' and r['case_id']=='case1':
            r.update(total_seconds=2.,fresh_r2=.79)
        if r['order']==1 and r['method']=='lattice' and r['case_id']=='case2':
            r['total_seconds']=2.
    values=[v for v in paired_cost_fidelity(rows) if v['view']=='all_token_position']
    peer=next(v for v in values if v['evaluated_method']=='spex' and v['order']==1 and v['allowed_r2_loss']==.02)
    assert peer['estimate']==.5 and peer['pairs']==2 and peer['qualifying_conditions']==1
    strict=next(v for v in values if v['evaluated_method']=='spex' and v['order']==1 and v['allowed_r2_loss']==0)
    assert strict['estimate']==0
    unpaired=next(v for v in values if v['order']==2)
    assert unpaired['estimate'] is None and unpaired['missing_pairs']==2


def test_matched_envelopes_pair_only_measured_and_include_grouping(tmp_path):
    from scaling_report import budget_envelopes
    fixture(tmp_path)
    _,rows,*_=collect(tmp_path)
    # Right-censored dimension without a recovered model never yields a frontier point.
    extra = [dict(rows[0],case_id='large',passage_id='large',d=128,d_prime=128,bin='97–128',
                  method=m,status='memory_limit',fresh_r2=None,seconds=0.1,total_seconds=.1)
             for m in ('lattice','spex')]
    for r in rows:
        if r['method']=='lattice' and r['order']==1 and r['status']=='ok':
            r['fresh_r2']=.96  # Equal-cost exact tie with order 2; retain lower order.
    entries,summary,pairs=budget_envelopes(rows+extra)
    a=next(x for x in entries if x['method']=='lattice' and x['case_id']=='case1' and x['cost']=='total_seconds' and x['budget']==5)
    assert a['best_r2']==.96 and a['selected_order']==1 and a['selected_cost']==3.
    a=next(x for x in summary if x['method']=='spex' and x['bin']=='2' and x['cost']=='total_seconds' and x['budget']==1)
    assert a['eligible_conditions']==2 and a['conditions_with_scored_fit_within_budget']==0
    a=next(x for x in pairs if x['view']=='all_token_position' and x['bin']=='2' and x['cost']=='total_model_rows' and x['budget']==1024)
    assert np.isclose(a['estimate'],.26) and a['passages']==2 and a['pairs']==2
    large=next(x for x in pairs if x['bin']=='97–128')
    assert large['estimate'] is None and large['paired_missing']==1 and large['eligible_paired_conditions']==1
