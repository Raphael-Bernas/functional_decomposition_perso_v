import json
from pathlib import Path

import pytest

from frontier_freeze import _schedule, freeze, frozen_jobs, key, stamp, verify_plan
from frontier_store import save


def test_integer_tokenizer_intersection_and_direct_deletion_degree_ten():
    sample=dict(case='x',split='evaluation',target_d=10,intervention='deletion',exact_ten=True,live=True,sensitivity=False)
    condition,jobs=_schedule(sample,{'qwen':10,'llama':11},'compact')
    assert condition['complete_audit'] and max(j['order'] or 0 for j in jobs)==10
    assert any(j['table']=='A' and j['order']==10 for j in jobs)
    assert _schedule(sample,{'qwen':0,'gemma':8},'extended')==(None,[])
    condition,jobs=_schedule(sample,{'qwen':10,'llama':9},'compact')
    assert not condition['complete_audit'] and all(j['table']!='A' for j in jobs)
    assert max(j['order'] or 0 for j in jobs)==9


def inputs(bundle):
    models=['qwen','llama']
    cases=[dict(id=f'{d}_{i}',passage_id=f'p{d}_{i}',split='evaluation',target_d=d) for d in (6,8) for i in range(2)]
    laws=['deletion','all_placeholder','all_contextual','informative_placeholder','informative_contextual']
    cond=[dict(case=c['id'],split='evaluation',target_d=c['target_d'],intervention=law,exact_ten=False,
               sensitivity=False,live=law=='deletion') for c in cases for law in laws]
    observations=[]
    for c in cond[::5]:
        _,jobs=_schedule(c,{m:c['target_d'] for m in models},'extended')
        for j in jobs:
            observations.append(dict(j,case=c['case'],intervention=c['intervention'], d=c['target_d'],
                                     job_wall_seconds=.001,model_seconds=.0001,model_tokens=6,model_rows=3,queries=3))
    data=stamp(dict(cases=cases,conditions=cond,observations=observations))
    save(bundle/'pilot_costs.json',data)
    for m in models:
        cal=stamp(dict(model=m,source=data['sha256'],hardware='measured-test-GPU',batch_size=16,
               dimensions={key(c):dict(d=c['target_d'],L=12) for c in cond},measurements=[dict(L=12,rows=[
                   dict(method='kernel',table='B',d=6,budget=64,queries=3,model_seconds=.0001,job_wall_seconds=.001)])]))
        save(bundle/(m+'-calibration.json'),cal)
    return models


def test_freeze_is_immutable_shared_and_refuses_too_small_target(tmp_path):
    models=inputs(tmp_path)
    info=freeze(tmp_path,models,target=.00001,hard=1)
    assert info['status']=='minimum_exceeds_target_or_missing_coverage'
    assert not (tmp_path/'frozen.json').exists()
    r=freeze(tmp_path,models,target=24,hard=48)
    assert r['status']=='ready'
    plan=json.loads((tmp_path/'frozen.json').read_text())
    for model in models:
        verify_plan(plan,model)
    c=plan['conditions'][0]
    assert frozen_jobs(plan,c,'qwen',6)==frozen_jobs(plan,c,'llama',6)
    with pytest.raises(ValueError,match='Tokenizer changed'):
        frozen_jobs(plan,c,'llama',7)
    with pytest.raises(ValueError):
        verify_plan(plan | {'models':['wrong']},'qwen')
    assert freeze(tmp_path,models,target=24,hard=48)['sha256']==r['sha256']


def test_watcher_stops_on_failed_or_stale_supervisor(tmp_path):
    from time import time
    from frontier_freeze import wait_for_pilot
    save(tmp_path/'clock.json',{'active':False,'status':'failed','updated':time()})
    with pytest.raises(RuntimeError,match='failed'):
        wait_for_pilot(tmp_path)
    save(tmp_path/'clock.json',{'active':True,'status':'running','updated':0})
    with pytest.raises(RuntimeError,match='heartbeat'):
        wait_for_pilot(tmp_path)
    save(tmp_path/'clock.json',{'active':False,'status':'time_limit','updated':time()})
    wait_for_pilot(tmp_path)
