"""Contract tests for the shared three-model, resource-bounded paper schedule."""
import json
from pathlib import Path
import sys
import time

import pytest

from frontier_freeze import frozen_jobs, key, verify_plan
from models import get_model
from paper_run import bounded, main
from paper_workload import (CAL_SECONDS, REPORT_SECONDS, TOTAL_SECONDS, LAWS, METHODS, MODELS,
                            candidate_design, freeze, job_stage, packaged, paper_conditions)


def dataset():
    source=packaged()
    conditions=paper_conditions(source)
    bundle=dict(cases=source['cases'],conditions=conditions,sha256='verified-source')
    geometry={}
    for m in MODELS:
        geometry[m]={key(c):dict(d=c['target_d']-(2 if c['intervention'].startswith('informative') else 0)+
                                   int(m=='llama' and c['target_d']==12),L=50) for c in conditions}
    return source,bundle,geometry


def test_new_sample_is_shared_and_preserves_core_and_order_ten():
    source,bundle,geometry=dataset()
    assert source['measured_jobs']==23995
    plan=candidate_design(bundle,geometry,2,'compact')
    assert len(plan['cases'])==8 and {c['split'] for c in plan['cases']}=={'evaluation'}
    assert len({c['passage_id'] for c in plan['cases']})==8
    for case in plan['cases']:
        cond=[c for c in plan['conditions'] if c['case']==case['id']]
        assert set(LAWS)<={c['intervention'] for c in cond}
        for c in cond:
            jobs=plan['jobs'][key(c)]; assert len({json.dumps(j,sort_keys=True) for j in jobs})==len(jobs)
            for m in MODELS:
                assert frozen_jobs(plan,c,m,geometry[m][key(c)]['d'])==jobs
            assert {j['method'] for j in jobs if j['table']=='B' and job_stage(j)=='paper_core'}==set(METHODS)
            assert {j['anchor_n'] for j in jobs if j['table']=='B' and j['budget']==128 and j['method']=='lattice'}=={2,4,8}
    c=next(c for c in plan['conditions'] if c['case']==plan['exact_ten_case'] and c['intervention']=='deletion')
    assert c['cold_sentinel'] and c['complete_audit']
    for method in ('faithful','sobol','exact_ksii','proxyshap'):
        assert sorted(j['order'] for j in plan['jobs'][key(c)] if j['table']=='A' and j['method']==method and j['timing_mode']=='cold')==list(range(1,11))
    assert {job_stage(j) for js in plan['jobs'].values() for j in js}=={'paper_core','paper_curve','frozen'}


def test_math_uses_matched_geometry_and_refuses_overbudget(monkeypatch):
    source,bundle,geometry=dataset()
    calibrations={}
    for m in MODELS:
        spec=get_model(m)
        calibrations[m]=dict(model=m,source=bundle['sha256'],source_model=spec.manifest(),sha256='test',
            elapsed_seconds=20,device='cuda',hardware='measured GPU',batch_size=16,dimensions=geometry[m],
            measurements=[dict(rows=[dict(intervention=name)],truth_model_seconds=2,truth_tokens=100)
                          for name in ('attention','deletion')])
    monkeypatch.setattr('paper_workload.calibrated_factors',lambda s,c:(1,1))
    monkeypatch.setattr('paper_workload.costing',lambda d,g,e:{m:dict(forecast_hours=d['per_bin']*6) for m in MODELS})
    result,trials=freeze(bundle,source,calibrations)
    assert result['per_bin']==6 and len(result['cases'])==24
    assert result['seconds_limit']+CAL_SECONDS+REPORT_SECONDS==TOTAL_SECONDS==48*3600
    assert result['calibration']['qwen2b']['checkpoint']==get_model('qwen2b').hub_id
    for m in MODELS: verify_plan(result,m)
    result,trials=freeze(bundle,source,calibrations,target_hours=10)
    assert result is None and min(t['per_bin'] for t in trials)==2
    calibrations['llama']['source_model']=get_model('qwen').manifest()
    with pytest.raises(ValueError,match='Invalid checkpoint'): freeze(bundle,source,calibrations)


def test_hard_window_carries_over_spent_time(tmp_path):
    ledger=tmp_path/'clock.json'
    ledger.write_text(json.dumps(dict(reserved_seconds=.86)))
    with (tmp_path/'lock').open('a') as lock:
        then=time.monotonic()
        assert bounded([sys.executable,'-c','import time; time.sleep(60)'],ledger,1,lock)!=0
        assert time.monotonic()-then<4
        value=json.loads(ledger.read_text())
        assert value['status']=='time_limit' and value['seconds']==1
        with pytest.raises(ValueError,match='exhausted'): bounded([sys.executable,'-V'],ledger,1,lock)


def test_status_is_read_only_without_calibrations(tmp_path,monkeypatch):
    call=[]
    monkeypatch.setattr('os.execv',lambda exe,args:call.extend(args))
    assert main(['gemma-base','--work-dir',str(tmp_path),'--status'])==0
    assert '--status' in call and '--profile' in call and 'paper' in call
    assert str(tmp_path/'runs/paper_run/design/paper_plan.json') in call
    with pytest.raises(SystemExit): main(['gemma-base','--work-dir',str(tmp_path)])
    assert not list(tmp_path.iterdir())
