import csv
from pathlib import Path
from unittest.mock import Mock

import pytest

from frontier_store import identity, save
from models import PAPER_MODELS, get_model
import replication_study as driver


def fixture_history(work, times):
    for model in PAPER_MODELS:
        root = driver.run_folder(work) if model=='qwen2b' else driver.matched_folder(work,model)
        save(root/'protocol.json',dict(model=get_model(model).manifest()))
        (root/'report').mkdir(parents=True)
        with (root/'report/passages.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(('d','complete_job_timed','elapsed_seconds'))
            for d,sec in zip((8,9,10),times,strict=True):
                writer.writerow((d,True,sec))
                writer.writerow((d,False,1))
            writer.writerow((8,False,''))


def test_freeze_sizes_only_with_paired_work_and_preserves_receipt(tmp_path):
    fixture_history(tmp_path,[30,60,90])
    root=driver.study_root(tmp_path)
    plan=driver.freeze_workload(tmp_path,root)
    assert plan['requested_count']==675 and plan['guarded_forecast_seconds']<=48*3600
    assert [*plan['historical_seconds_by_model_dimension']['gemma-base'].values()]==[30,60,90]
    assert plan==driver.freeze_workload(tmp_path,root)
    save(root/'workload.json',dict(plan,requested_count=1000))
    with pytest.raises(ValueError,match='integrity'):
        driver.freeze_workload(tmp_path,root)


def test_refuse_wrong_checkpoint_when_budgeting(tmp_path):
    fixture_history(tmp_path,[20,30,70])
    root=driver.matched_folder(tmp_path,'gemma-base')
    save(root/'protocol.json',dict(model=get_model('gemma').manifest()))
    with pytest.raises(ValueError,match='Wrong prior checkpoint'):
        driver.freeze_workload(tmp_path,driver.study_root(tmp_path))


def test_blocks_complete_common_prefix_before_new_passages_and_reserve_report():
    cases=[dict(id=str(n),d=8) for n in range(90)]
    records={k:{} for k in PAPER_MODELS}
    rec=dict(d=8,seconds=25,full_timing=True)
    records['qwen2b']={'0':rec,'1':rec}
    records['llama']={'0':rec}
    records['gemma-base']={'0':rec}
    times={k:{'8':25.} for k in PAPER_MODELS}
    assert driver.affordable_block(cases,records,times,{},driver.REPORT_RESERVE)==[]
    # Passage 1 only needs two models, costing two loads plus two fits.
    assert driver.affordable_block(cases,records,times,{},driver.REPORT_RESERVE+215)==['1']
    assert driver.affordable_block(cases,records,times,{},99_999)==[str(i) for i in range(1,31)]


def test_partial_worker_completes_only_pending_models_and_original_prefix(tmp_path, monkeypatch):
    import assets
    import frontier_proxy
    import replication_panel
    import replication_report
    cases=[dict(id=f'new-{n}',d=8,task='foo',span_kind='window') for n in range(5)]
    panel=dict(cases=cases);panel['sha256']=identity(panel)
    root=driver.study_root(tmp_path)
    fixture_history(tmp_path,[20,25,30])
    config=dict(batch_request=16,dtype='torch.float16',model=get_model('qwen2b').manifest())
    monkeypatch.setattr(driver,'reference_settings',lambda reference:config)
    monkeypatch.setattr(frontier_proxy,'warm_proxy',lambda:'1.9.0')
    monkeypatch.setattr(replication_panel,'freeze_replication_panel',lambda *args:panel)
    monkeypatch.setattr(replication_panel,'model_cases',lambda panel,key:panel['cases'])
    monkeypatch.setattr(assets,'checkpoint_path',lambda work,k,download:Path(k))
    monkeypatch.setattr(assets,'checkpoint_info',lambda path,key:(get_model(key),get_model(key).manifest()))
    monkeypatch.setattr(driver,'BLOCK',2)
    order=[]
    def record(k,cid):
        rec=dict(case=cid,d=8,model=k,seeds=[0,1],seconds=28,full_timing=True,panel_sha256=panel['sha256'])
        for seed in driver.SEEDS:
            save(root/k/'cases'/cid/f'seed-{seed}/result.json',{})
        save(root/k/'cases'/cid/'done.json',rec)
        return rec
    record('qwen2b','new-0')
    def run_model(k, ids, local, root, config, sha, source, records, end, loads):
        for cid in ids:
            if cid not in records[k]:
                assert local[cid]['id']==cid and sha==panel['sha256'] and source[1]==get_model(k)
                records[k][cid]=record(k,cid)
                order.append((k,cid))
    monkeypatch.setattr(driver,'run_model_block',run_model)
    def report(root,panel):
        completed=driver.completed_receipts(root,panel)
        n=len(set.intersection(*(set(v) for v in completed.values())))
        path=root/'report'
        save(path/'counts.json',dict(fully_scored_three_models=n))
        return path
    monkeypatch.setattr(replication_report,'build_report',report)
    driver.worker(tmp_path,root,driver.time.monotonic()+3600*48)
    assert len(order)==14 and order[:5]==[('qwen2b','new-1'),('llama','new-0'),('llama','new-1'),
                                          ('gemma-base','new-0'),('gemma-base','new-1')]
    assert driver.read(root/'progress.json')['matched']==5
    assert driver.read(root/'report/counts.json')['fully_scored_three_models']==5
    assert driver.read(root/'gemma-base/protocol.json')['model']==get_model('gemma-base').manifest()
    order.clear()
    driver.worker(tmp_path,root,driver.time.monotonic()+3600*48)
    assert order==[]

    # The supervisor may restart near its hard limit after a partially fitted block.
    # Publish coverage but never label an empty common run as successful.
    other=tmp_path/'interrupted-run'
    with pytest.raises(RuntimeError,match='No three-model passage'):
        driver.worker(tmp_path,other,driver.time.monotonic()+1)
    assert driver.read(other/'report/counts.json')['fully_scored_three_models']==0


def test_supervisor_counts_preparation_and_blocks_under_one_shared_clock(tmp_path,monkeypatch):
    started=Mock(return_value=0)
    monkeypatch.setattr(driver,'bounded',started)
    assert driver.main(['--work-dir',str(tmp_path)])==0
    args=started.call_args.args
    assert args[1]==driver.study_root(tmp_path)/'clock.json' and args[2]==48*3600
    assert '--worker' in args[0]
    with pytest.raises(SystemExit):
        driver.main(['--work-dir',str(driver.ROOT/'wrong')])
