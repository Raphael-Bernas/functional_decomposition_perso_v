import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fair_condition import cube_part, economy_part, economical_all_orders, grid_part, lattice_part
from fair_design import design, forecast
from fair_inputs import get_truth
from fair_oracle import fixed_prompt_oracle
from fair_report import collect, paired, recover_incomplete, report, summarize
from model import PromptOracle


def test_previous_runner_resume_keeps_plan_and_rejects_scientific_changes(tmp_path):
    from hashlib import sha256
    from fair_resume import _CURRENT, _PREVIOUS, install_run_plan

    root = Path(__file__).resolve().parents[1]
    current = {p.name: sha256(p.read_bytes()).hexdigest() for p in root.glob('fair*.py')}
    assert {name: current[name] for name in _CURRENT} == _CURRENT
    previous = current | _PREVIOUS
    del previous['fair_resume.py']
    path = tmp_path / 'plan.json'
    original = dict(code=previous, hardware='L40S', epsilon=.05)
    path.write_text(json.dumps(original))
    expected_bytes = path.read_bytes()
    proposal = dict(original, code=current)
    install_run_plan(path, proposal)
    assert path.read_bytes() == expected_bytes
    assert json.loads((tmp_path / 'resume-runner.json').read_text())['original'] == _PREVIOUS
    for changed in (dict(proposal, epsilon=.1), dict(proposal, hardware='4090'),
                    dict(proposal, code=current | {'fair_lattice.py': 'changed'}),
                    dict(proposal, code=current | {'fair_comparision.py': 'unknown runner'})):
        with pytest.raises(ValueError, match='differs from this configuration'):
            install_run_plan(path, changed)


def test_report_holds_its_own_writer_lock(tmp_path, monkeypatch):
    import fcntl
    import fair_report

    def check_lock(out, dest):
        assert out == tmp_path
        with (dest/'.lock').open('a') as other_report:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other_report, fcntl.LOCK_EX | fcntl.LOCK_NB)

    monkeypatch.setattr(fair_report, '_write_report', check_lock)
    with (tmp_path/'.lock').open('a') as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fair_report.report(tmp_path)
    with (tmp_path/'report'/'.lock').open('a') as next_report:
        fcntl.flock(next_report, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_preregistered_geometry_without_observing_scores():
    cases=[]
    jobs=[]
    for n,d in enumerate((7,8,15,33,65,125)):
        cases.append(dict(id=f'id{n}', passage_id=f'p{n}', task='test',target_d=d,
                          geometry={m:dict(d=d) for m in ['gemma','qwen','llama']}))
        jobs.append(dict(case_id=f'id{n}',specs=[['all','mask','position','standard']]))
    plan=design(dict(cases=cases),dict(cases=jobs))
    assert {j['case_id'] for j in plan}=={j['id'] for j in cases}
    assert max(j['max_features'] for j in plan)==10
    assert len({(j['case_id'],tuple(j['spec'])) for j in plan})==len(plan)
    assert forecast(plan)['planning_hours']<72
    assert design(dict(cases=cases[::-1]),dict(cases=jobs[::-1]))==plan


def make_game():
    rng=np.random.default_rng(515)
    d=4
    rows=np.array([[m>>i & 1 for i in range(d)] for m in range(16)])
    base=rng.normal(size=180)
    w=rng.normal(0,.15,size=(4,180))
    logits=torch.as_tensor(base+rows@w+np.prod(rows[:,1:],axis=-1)[:,None]*rng.normal(size=180),
                           dtype=torch.float32)
    calls=[]
    def evaluate(x):
        calls.append(len(x))
        return logits[x@2**np.arange(d)]
    def counters():
        return dict(model_rows=sum(calls), model_forwards=len(calls),model_seconds=0.,model_tokens=4*sum(calls))
    model=SimpleNamespace(device='cpu',vocab=180,logits=evaluate,counters=counters,
                          tokenizer=SimpleNamespace(decode=str))
    oracle=PromptOracle(model,rows[0],[0,1],0,targets={'top128_other','choice_probability','choice_raw_probability'})
    return dict(oracle=oracle,anchors=rows[[0,2,7,9]],fresh=rows[[0,3,11,12]],recipients=rows[[0,4,8]],
                groups=[[i] for i in range(d)],masks=[2,4,7,11,15],seed=512,length=d,gold=0,match=None)


def test_paper_pipeline_and_interrupted_prefix(tmp_path):
    pytest.importorskip('shapiq')
    from threadpoolctl import threadpool_limits
    root=tmp_path/'run'
    out=root/'cases'/'id'/'matched'
    out.mkdir(parents=True)
    data=make_game()
    raw=data['oracle']
    data['oracle']=fixed_prompt_oracle(raw,4)
    truth,src=get_truth(data,out/'truth.npz',4,0,lambda:None)
    assert src=='new_study'
    data['oracle']=raw
    meta=dict(case='id',passage_id='p1',spec=['all','mask','position','standard'],
              d=4,d_prime=4,native_correct=True,grouping_seconds=.2,
              mask_hex=[hex(i) for i in data['masks']])
    (out/'condition.json').write_text(json.dumps(meta))
    with threadpool_limits(limits=1):
        lattice_part(data,truth,out,4,lambda:None,None)
        grid_part(data,truth,out,4,lambda:None)
        economy_part(data,truth,out,4,lambda:None)
        economical_all_orders(data,truth,out,4,lambda:None)
    (out/'done.json').write_text('{}')
    assert all((out/f).is_file() for f in ('kernel-full.json','sobol.json','lattice.json'))
    rows,events,status,totals,costs=collect(root)
    assert events and totals and status[0]['lattice_status']=='epsilon'
    assert all(r['total_seconds']>=r['seconds'] for r in rows if r['seconds'] is not None)
    pairs=paired(rows)
    assert pairs and all(r['n_passages']==1 and r['mean_r2_delta_lo'] is None for r in summarize(pairs))
    report(root)
    assert (root/'report'/'paired_relative_to_stop.csv').exists()
    assert (root/'report'/'fixed_order_crossover.png').stat().st_size > 0
    recorded=json.loads((out/'lattice.json').read_text())
    (out/'lattice.json').unlink()
    recovered=recover_incomplete(root)
    assert recovered[0]['paid_terms']==recorded['paid_terms']
    assert recovered[0]['r2']==pytest.approx(recorded['scores_by_order']['4']['canonical']['fresh']['r2'])
