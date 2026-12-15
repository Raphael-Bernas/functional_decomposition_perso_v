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
