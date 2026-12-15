import csv
import json
from collections import Counter

import pytest

from frontier_store import identity, save
from models import PAPER_MODELS, get_model
import updated_search_cohorts as cohorts


def signed(path, obj):
    obj = dict(obj, sha256=identity(obj))
    save(path,obj)
    return obj


def passage(cid):
    geom = {m:dict(positions=list(range(8)), L=11, choice_ids=[1,2], native_span_tokens=8,
                   deletion_text_sha256='a'*64, physical_partition_sha256='b'*64) for m in PAPER_MODELS}
    return dict(id=cid,d=8,task='multirc',span_kind='whole_span',text=cid,mutable_span=[0,5],geometry=geom)


def model(root, m, rows, settings, **extras):
    q = dict(cases=rows,sha256=identity(rows))
    if 'panel_sha256' in extras:
        q['panel_sha256'] = extras['panel_sha256']
    save(root/'queue.json',q)
    proto = dict(settings,model=get_model(m).manifest(),queue_sha256=q['sha256'],**extras)
    save(root/'protocol.json',proto)
    save(root/'execution.json',dict(revision=get_model(m).manifest(),device='cuda',dtype='torch.float16'))
    return proto


def receipt(root, row, status, **extra):
    case = root/'cases'/row['id']
    if status == 'pending':
        return
    if status == 'partial':
        case.mkdir(parents=True)
        return
    save(case/'done.json',dict(case=row['id'],d=8,task='multirc',span_kind='whole_span',seeds=[0,1],**extra))
    for rep in [0,1]:
        save(case/f'seed-{rep}/result.json',dict(case=row['id'], replicate=rep))
        save(case/f'seed-{rep}/design.json',{})
    (case/'deletion').mkdir()
    (case/'deletion/truth.npz').touch()


def report(folder, cases, statuses, old, pid):
    records = [dict(case=c['id'],d=8,task='multirc',span_kind='whole_span',**s) for c,s in zip(cases,statuses,strict=True)]
    for r in records:
        r['in_joint_table' if old else 'scored_in_all_three'] = all(r[m] == 'scored' for m in PAPER_MODELS)
    hist = {m:dict(Counter(r[m] for r in records)) for m in PAPER_MODELS}
    counts = dict(planned_passages=len(records),scored_in_all_three=1,per_model=hist) if old else dict(
        planned=len(records),fully_scored_three_models=1,per_model_status=hist,complete_three_model_seed_fits=336)
    save(folder/'report/counts.json',dict(counts,panel_sha256=pid))
    file = folder/'report'/('passage_coverage.csv' if old else 'coverage.csv')
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)


@pytest.fixture
def sources(tmp_path,monkeypatch):
    runs = tmp_path/'runs'
    old, new = runs/'deletion-matched-v1',runs/'deletion-replication-v1'
    ref = runs/'deletion-extended-v1/qwen2b'
    settings = dict(dimensions=[8,9,10],seeds=[0,1],retain_probability=.8,code_version=1,
                    readout='intact top 128 + OTHER',local_gold='all masks',batch_request=16,dtype='torch.float16')
    oldcases = [passage('original')]
    strip = lambda c:{k:v for k,v in c.items() if k != 'geometry'}
    config = model(ref,'qwen2b',list(map(strip,oldcases)),settings)
    receipt(ref,oldcases[0],'scored')
    save(ref/'clock.json',dict(status='complete',active=False))
    save(ref/'progress.json',dict(stage='complete',completed=1))
    stamp=dict(queue_sha256=config['queue_sha256'],protocol_sha256=identity(config),completed=1,
               completed_ids_sha256=identity(['original']))
    revisions = {m:get_model(m).revision for m in PAPER_MODELS}
    panel = signed(old/'design/panel.json',dict(schema=1,tokenizers=revisions,source=stamp,cases=oldcases,excluded=[]))
    pid=panel['sha256']
    monkeypatch.setattr(cohorts,'ORIGINAL_PANEL_SHA256',pid)
    for m in PAPER_MODELS[1:]:
        model(old/m,m,[dict(strip(c),**c['geometry'][m]) for c in oldcases],settings,
              reference_protocol_sha256=identity(config),panel_sha256=pid)
        receipt(old/m,oldcases[0],'scored',panel_sha256=pid)
        save(old/m/'progress.json',dict(stage='complete',completed=1,panel_sha256=pid))
    scored=dict.fromkeys(PAPER_MODELS,'scored')
    report(old,oldcases,[scored],True,pid)
    rows=[passage(cid) for cid in ('fresh','flat','unfinished')]
    statuses=[scored,dict(scored,llama='undefined'),dict(scored,llama='pending',**{'gemma-base':'partial'})]
    plan=signed(new/'workload.json',dict(requested_count=900))
    panel=signed(new/'design/panel.json',dict(schema=1,tokenizers=revisions,history={'extended':stamp},dimensions=[8,9,10],
                                               requested_count=900,shortfall=897,cases=rows))
    pid=panel['sha256']
    for m in PAPER_MODELS:
        model(new/m,m,[dict(strip(c),**c['geometry'][m]) for c in rows],settings,panel_sha256=pid,
              source_settings_sha256=identity(config),workload_sha256=plan['sha256'],scientific_source_sha256='digest',
              study='deletion-replication-v1')
        for c,r in zip(rows,statuses,strict=True):
            receipt(new/m,c,r[m],panel_sha256=pid,model=m,
                    seed_statuses=['ok','excluded' if r[m] == 'undefined' else 'ok'])
    report(new,rows,statuses,False,pid)
    save(new/'clock.json',dict(status='complete',active=False))
    save(new/'progress.json',dict(stage='complete',jointly_scored=1,matched=2,planned=3,panel_sha256=pid,
                                  completed_by_model=dict(zip(PAPER_MODELS,[3,2,2],strict=True))))
    return tmp_path


def test_exact_paths_denominators_and_unfinished_cases(sources):
    both=cohorts.discover(sources)
    assert list(both)==['original','replication']
    assert both['original'].model_roots['qwen2b'].name=='qwen2b'
    assert both['original'].model_roots['qwen2b'].parent.name=='deletion-extended-v1'
    fresh=both['replication']
    assert fresh.provenance['requested']==900 and fresh.planned_count==3
    assert [c['id'] for c in fresh.cases]==['fresh']
    assert [r['scored_in_all_three'] for r in fresh.coverage]==[True,False,False]


@pytest.mark.parametrize('change,expected',[('manifest','checksum'),('protocol','pinned model'),('receipt','eligibility'),
                                          ('seed','missing original seed'),('coverage','joint eligibility'),
                                          ('running','not terminal'),('stale','coverage is stale')])
def test_unusable_or_mismatched_results_rejected(sources,change,expected):
    new=sources/'runs/deletion-replication-v1'
    if change == 'manifest':
        path=new/'design/panel.json'; doc=json.loads(path.read_text());doc['requested_count']=42; save(path,doc)
    elif change == 'protocol':
        path=new/'llama/protocol.json';doc=json.loads(path.read_text());doc['model']=get_model('gemma').manifest();save(path,doc)
    elif change == 'receipt':
        path=new/'llama/cases/flat/done.json';doc=json.loads(path.read_text());doc['seed_statuses']=['ok','ok'];save(path,doc)
    elif change == 'seed':
        (new/'llama/cases/fresh/seed-1/design.json').unlink()
    elif change == 'coverage':
        path=new/'report/coverage.csv';path.write_text(path.read_text().replace('undefined','scored'))
    elif change == 'running':
        save(new/'clock.json',dict(active=True,status='running'))
    else:
        (new/'llama/cases/unfinished').mkdir()
    with pytest.raises(ValueError,match=expected):
        cohorts.discover(sources,('replication',))


def test_original_panel_cannot_be_substituted_even_if_old_queue_self_consistent(sources):
    root=sources/'runs/deletion-matched-v1'
    file=root/'design/panel.json'
    other=json.loads(file.read_text())
    del other['sha256']
    other['excluded']=[{'case':'another'}]
    panel=signed(file, other)
    counts_file=root/'report/counts.json'
    counts=json.loads(counts_file.read_text())
    save(counts_file,dict(counts,panel_sha256=panel['sha256']))
    with pytest.raises(ValueError,match='original frozen 118'):
        cohorts.discover(sources,('original',))


def test_deadline_accepts_finalized_coverage_but_rejects_later_receipts(sources):
    root=sources/'runs/deletion-replication-v1'
    save(root/'clock.json',dict(active=False,status='time_limit'))
    save(root/'progress.json',dict(stage='working'))
    result=cohorts.discover(sources,('replication',))['replication']
    assert result.provenance['stop']=='time_limit' and len(result.cases)==1
    receipt(root/'llama',passage('unfinished'),'scored',panel_sha256=result.panel_sha256,
            model='llama',seed_statuses=['ok','ok'])
    with pytest.raises(ValueError,match='coverage is stale'):
        cohorts.discover(sources,('replication',))


def test_live_discovers_each_models_new_receipts_without_an_interim_report(sources):
    new = sources/'runs/deletion-replication-v1'
    save(new/'clock.json',dict(active=True,status='running'))
    save(new/'progress.json',dict(stage='working'))
    for name in ('counts.json','coverage.csv'):
        (new/'report'/name).unlink()
    snapshot = cohorts.discover(sources,live=True)
    fresh = snapshot['replication']
    assert snapshot['original'].provenance['source_terminal']
    assert not fresh.provenance['source_terminal'] and fresh.provenance['coverage_source'] == 'receipts'
    assert [r['id'] for r in fresh.frozen_cases] == ['fresh','flat','unfinished']
    assert [r['id'] for r in fresh.cases] == ['fresh']
    assert fresh.coverage[-1]['qwen2b'] == 'scored' and fresh.coverage[-1]['llama'] == 'pending'
    cid = 'unfinished'
    for m in ['llama','gemma-base']:
        receipt(new/m,passage(cid),'scored',panel_sha256=fresh.panel_sha256,model=m,seed_statuses=['ok','ok'])
    after = cohorts.discover(sources,('replication',),live=True)['replication']
    assert after.source_identity == fresh.source_identity
    assert after.provenance['coverage_sha256'] != fresh.provenance['coverage_sha256']
    assert [r['id'] for r in after.cases] == ['fresh','unfinished']
    # Preserve the measured games if the supervisor subsequently fails. They
    # are usable in a snapshot but cannot establish full replication coverage.
    save(new/'clock.json',dict(active=False,status='failed'))
    failed = cohorts.discover(sources,('replication',),live=True)['replication']
    assert failed.cases == after.cases and not failed.provenance['source_terminal']


def test_live_final_verifies_published_table_and_keeps_stable_identity(sources):
    new = sources/'runs/deletion-replication-v1'
    final = cohorts.discover(sources,('replication',),live=True)['replication']
    assert final.provenance['source_terminal'] and final.provenance['coverage_source'] == 'published'
    save(new/'clock.json',dict(active=True,status='running'))
    same = cohorts.discover(sources,('replication',),live=True)['replication']
    assert same.source_identity == final.source_identity and same.coverage == final.coverage
    save(new/'clock.json',dict(active=False,status='complete'))
    path = new/'report/counts.json'
    counts = json.loads(path.read_text())
    save(path,dict(counts,fully_scored_three_models=2))
    with pytest.raises(ValueError,match='reported baseline'):
        cohorts.discover(sources,('replication',),live=True)


def test_live_time_limit_counts_newly_committed_games(sources):
    new = sources/'runs/deletion-replication-v1'
    save(new/'clock.json',dict(active=False,status='time_limit'))
    save(new/'progress.json',dict(stage='working'))
    pid = json.loads((new/'design/panel.json').read_text())['sha256']
    for m in ['llama','gemma-base']:
        receipt(new/m,passage('unfinished'),'scored',panel_sha256=pid,model=m,seed_statuses=['ok','ok'])
    fresh = cohorts.discover(sources,('replication',),live=True)['replication']
    assert fresh.provenance['stop'] == 'time_limit' and fresh.provenance['source_terminal']
    assert fresh.provenance['coverage_source'] == 'receipts' and len(fresh.cases) == 2


def test_live_accepts_model_not_yet_loaded_when_no_committed_games(sources):
    new = sources/'runs/deletion-replication-v1'
    save(new/'clock.json',dict(active=True,status='running'))
    for p in (new/'gemma-base'/'cases').glob('*/done.json'):
        p.unlink()
    ex = new/'gemma-base/execution.json'
    ex.unlink()
    fresh = cohorts.discover(sources,('replication',),live=True)['replication']
    assert not fresh.cases and fresh.provenance['jointly_scored'] == 0
    assert set(r['gemma-base'] for r in fresh.coverage) == {'partial'}
    assert sum(r['qwen2b'] == 'scored' for r in fresh.coverage) == 3
    (new/'qwen2b/execution.json').unlink()
    with pytest.raises(ValueError,match='execution.json'):
        cohorts.discover(sources,('replication',),live=True)


def test_new_receipt_after_scan_is_picked_up_on_next_pass(sources,monkeypatch):
    new = sources/'runs/deletion-replication-v1'
    save(new/'clock.json',dict(active=True,status='running'))
    scan = cohorts._live_coverage
    def race(root,cases):
        cov, records = scan(root,cases)
        pid = json.loads((root/'design/panel.json').read_text())['sha256']
        receipt(root/'llama',passage('unfinished'),'scored',panel_sha256=pid,model='llama',seed_statuses=['ok','ok'])
        return cov,records
    monkeypatch.setattr(cohorts,'_live_coverage',race)
    before = cohorts.discover(sources,('replication',),live=True)['replication']
    assert before.coverage[-1]['llama'] == 'pending'
    monkeypatch.setattr(cohorts,'_live_coverage',scan)
    after = cohorts.discover(sources,('replication',),live=True)['replication']
    assert after.coverage[-1]['llama'] == 'scored' and before.source_identity == after.source_identity


def test_live_checks_source_grid_for_unpaired_scored_model(sources):
    new = sources/'runs/deletion-replication-v1'
    save(new/'clock.json',dict(active=True,status='running'))
    (new/'qwen2b/cases/unfinished/deletion/truth.npz').unlink()
    with pytest.raises(ValueError,match='missing deletion grid'):
        cohorts.discover(sources,('replication',),live=True)
