import json

import numpy as np
import pytest

from deletion_core.fit import BASIS, fit_seed as old_fit_seed
from deletion_extended_fit import _randomize, budgets_for
from frontier_games import _banks
from frontier_store import identity, save
import updated_search_study as driver


def fixture_case(tmp_path):
    cid, d = 'small-case', 8
    root = tmp_path/'old'
    folder = root/'cases'/cid
    grid = folder/'deletion'
    grid.mkdir(parents=True)
    pos = list(range(1,9))
    ids = np.array([4,3,7,7,5,6,9,10,11,2], dtype='<i4')
    anchors, fresh = _banks(ids, pos, {}, None, 'deletion', 4102)
    original = dict(anchors=anchors, positions=pos, baseline=anchors[1], fresh=fresh)
    save(grid/'intervention.json',original)
    original = driver.read(grid/'intervention.json')
    physical, lookup = [], {}
    for mask in range(1<<d):
        seq = tuple(np.delete(ids,[p for j,p in enumerate(pos) if not mask & (1<<j)]))
        physical.append(lookup.setdefault(seq,len(lookup)))
    first = np.arange(len(lookup))/len(lookup)/4+.1
    y = np.zeros((len(lookup),129))
    y[:,0], y[:,-1] = first,1-first
    masks = np.arange(1<<d)
    val = np.arange(16,144)
    data = dict(m_local=masks, y_local=y[physical], physical_ids=physical, complete=True,
                m_validation=val, y_validation=y[physical][val])
    np.savez(grid/'truth.npz',**data)
    coords = dict(top_ids=list(range(128)),choice_ids=[8,9])
    save(folder/'output_coordinates.json',coords)
    save(grid/'condition.json',dict(case=cid,d=d,task='test',native={'choice_ids':coords['choice_ids']},
         L=len(ids), unique_inputs=len(lookup),passage_id='passage',gold='1'))
    geom = dict(positions=pos,L=len(ids),choice_ids=coords['choice_ids'],physical_partition_sha256=identity(physical))
    case = dict(id=cid,d=d,task='test',span_kind='question',passage_id='passage',gold='1',model_geometry=geom)
    for rep in driver.SEEDS:
        path = folder/f'seed-{rep}'
        path.mkdir()
        design, validation = _randomize(cid,d,original,val,rep)
        job = dict(case=cid,d=d,replicate=rep,include_proxy=True,budgets=list(budgets_for(d)),
                   fit_seed=old_fit_seed(cid,rep),truth_sha256=driver.digest(grid/'truth.npz'),
                   original_intervention_sha256=driver.digest(grid/'intervention.json'))
        save(path/'design.json',job | dict(positions=pos,anchors=design['anchors'],validation=validation))
        fits = [dict(case=cid,replicate=rep,d=d,method=m,budget=b,budget_fraction=b/(1<<d),audit_r2=.72,
                nonzero=8, queries=32,order=2,local_tv=.01,uniform_r2=.9,audit_r2_p65=.82,audit_r2_p90=.92)
                for m in [*BASIS,'proxyshap'] for b in job['budgets']]
        save(path/'result.json',job | dict(fits=fits,status='ok'))
        stops = {str(.1):dict(paid_count=2,computed_nodes=4,cost={'queries':10})}
        np.savez(path/'lattice_trace.npz',threshold_stops=json.dumps(stops),
                 original=np.ones((3,129)),centered=np.ones((3,129)))
        with (path/'lattice_checkpoints.csv').open('w') as stream:
            stream.write('method,terms,block_kind,fit_queries,anchor_mse,anchor_variance,order,audit_r2,local_tv,uniform_r2\n')
            for m in ('centered','original'):
                for j,q in ((1,10),(2,30)):
                    stream.write(f'{m},{j},paid-block,{q},0.1,1.0,1,0.8,0.02,0.5\n')
    return ('original','qwen2b',case,root,root,tmp_path/'out','protocol','panel'), data


def test_replay_resumes_after_one_seed_and_seals_source(tmp_path):
    task, _ = fixture_case(tmp_path)
    _,_,case,source,_,out,_,_ = task
    p = source/'cases'/case['id']/'seed-1/design.json'
    good = p.read_bytes()
    dirty = driver.read(p)
    dirty['validation'][0] ^= 1
    save(p,dirty)
    with pytest.raises(ValueError,match='actual saved selector draws'):
        driver.replay_case(task)
    dest = out/'original/qwen2b/cases'/case['id']/'seed-0/result.json'
    seal = dest.read_bytes()
    assert not (dest.parent.parent/'seed-1/result.json').exists()
    p.write_bytes(good)
    assert driver.replay_case(task) == 1
    assert driver.replay_case(task) == 2
    assert dest.read_bytes() == seal
    shard = driver.read(dest)
    assert len(shard['fits']) == 88 and len(shard['native']) == 18
    stops = [r for r in shard['native'] if r['method']=='original']
    assert [(r['reached'],r['fit_queries']) for r in stops] == [(True,10),(False,30),(False,30)]
    with p.open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError,match='checkpoint or source changed'):
        driver.replay_case(task)
    p.write_bytes(good)
    shard['fits'][0]['nonzero'] = 1
    save(dest,shard)
    with pytest.raises(ValueError,match='checkpoint or source changed'):
        driver.replay_case(task)


def test_physical_query_ids_checked_against_deletions(tmp_path):
    task,data = fixture_case(tmp_path)
    case = task[2]
    folder = task[3]/'cases'/case['id']
    data['physical_ids'] = np.arange(256)
    np.savez(folder/'deletion/truth.npz',**data)
    with pytest.raises(ValueError,match='stored physical IDs'):
        driver.load_grid(folder,case)


def test_status_read_only(tmp_path,capsys):
    assert driver.main(['--work-dir',str(tmp_path),'--status']) == 0
    assert 'No progress recorded' in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def live_panel(available, *, terminal=False, name='replication'):
    from updated_search_cohorts import Cohort
    c = dict(id='one',task='test',d=8,span_kind='question',passage_id='p',gold='1',
             geometry={m:{} for m in driver.MODELS})
    statuses = {m:('scored' if m in available else 'pending') for m in driver.MODELS}
    joint = all(s == 'scored' for s in statuses.values())
    coverage = [dict(case=c['id'], **statuses, scored_in_all_three=joint)]
    return Cohort(name, name+'-hash', [c] if joint else [], dict.fromkeys(driver.MODELS,'unused'),
                  1, coverage, dict(panel_sha256=name+'-hash',source_terminal=terminal), [c])


def clock(active=True, fresh=True):
    return dict(status='running' if active else 'complete',active=active,
                updated=10 if active else 11,heartbeat=driver.time.time()-(0 if fresh else 720),
                pid=21,stage='fitting' if active else 'complete',host='deel14')


def test_receipt_by_model_follow_then_final_no_duplicate_fits(tmp_path,monkeypatch):
    import updated_search_report as report
    available = {'original':live_panel(driver.MODELS,terminal=True,name='original'),
                 'replication':live_panel(['qwen2b'])}
    state = clock()
    monkeypatch.setattr(driver,'producer_clock',lambda _:dict(state))
    monkeypatch.setattr(driver,'snapshot',lambda *_:dict(available))
    def advance(_):
        state.update(clock(active=False))
        available['replication'] = live_panel(driver.MODELS,terminal=True)
    monkeypatch.setattr(driver.time,'sleep',advance)
    passes = []
    def fit(batch,workers,callback):
        keys = [(t[0],t[1],t[2]['id']) for t in batch]
        passes.append(keys)
        for key in keys:
            callback(key,0)
    monkeypatch.setattr(driver,'fit_available',fit)
    reports=[]
    monkeypatch.setattr(report,'build_report',lambda root,cohorts,output:reports.append(len(cohorts['replication'].cases)))
    driver.main(['--work-dir',str(tmp_path),'--poll-seconds','1'])
    assert [len(p) for p in passes] == [4,2] and set(passes[0]).isdisjoint(passes[1])
    assert reports == [0,1]
    out=tmp_path/'runs'/driver.RUN
    final=driver.read(out/'progress.json')
    assert final['status']=='complete' and final['verified_seeds']==final['planned_seeds']==12
    assert driver.read(out/'source_panels.json')['replication'] == available['replication'].source_identity


@pytest.mark.parametrize('snapshot,expected',[(True,'caught_up'),(False,'source_stalled')])
def test_one_pass_on_stale_clock_keeps_completed_receipts(tmp_path,monkeypatch,snapshot,expected):
    import updated_search_report as report
    panels = {'replication':live_panel(['qwen2b','llama'])}
    monkeypatch.setattr(driver,'producer_clock',lambda _:clock(fresh=False))
    monkeypatch.setattr(driver,'snapshot',lambda *_:panels)
    monkeypatch.setattr(driver.time,'sleep',lambda _:pytest.fail('cannot wait forever on a stale producer'))
    def consume(tasks,_,done):
        for t in tasks:
            done((t[0],t[1],t[2]['id']),0)
    monkeypatch.setattr(driver,'fit_available',consume)
    monkeypatch.setattr(report,'build_report',lambda *a,**kw:None)
    opts=['--snapshot'] if snapshot else []
    driver.main(['--work-dir',str(tmp_path),*opts])
    state=driver.read(tmp_path/'runs'/driver.RUN/'progress.json')
    assert state['status']==expected and state['verified_seeds']==4


def test_source_and_legacy_plan_compatible_across_live_runs(tmp_path):
    p=live_panel(driver.MODELS,terminal=True)
    # Legacy plan included a bytecode-independent scheduler source digest in addition to the formulas.
    plan=driver.study_plan(tmp_path)
    old=dict(plan,schema=1,cohorts={'replication':dict(panel_sha256=p.panel_sha256,
             scored_cases=['one'],provenance=p.provenance)})
    old['code_sha256']=old['code_sha256'] | {'updated_search_study.py':
        'bffca6d58b6ea34a84b45a616d8c94baeb73c8a5907b3932f5503e536005bf9d'}
    save(tmp_path/'plan.json',old)
    assert driver.study_plan(tmp_path)==old
    driver.check_sources(tmp_path,old,{'replication':p})
    early=live_panel([])
    with pytest.raises(ValueError,match='legacy replay'):
        driver.check_sources(tmp_path,old,{'replication':early})
    driver.check_sources(tmp_path,plan,{'replication':early})
    early.provenance['panel_sha256']='different'
    with pytest.raises(ValueError,match='source identity'):
        driver.check_sources(tmp_path,plan,{'replication':early})


def test_discovery_failure_persists_reason_and_does_not_run_fit(tmp_path,monkeypatch):
    def fail(*args):
        raise ValueError('bad source fingerprint')
    monkeypatch.setattr(driver,'snapshot',fail)
    with pytest.raises(ValueError,match='bad source fingerprint'):
        driver.main(['--work-dir',str(tmp_path)])
    state=driver.read(tmp_path/'runs'/driver.RUN/'progress.json')
    assert state['status']=='failed' and 'bad source fingerprint' in state['error']
