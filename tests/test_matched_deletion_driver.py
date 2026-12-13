import copy
from pathlib import Path
from unittest.mock import Mock

import pytest

import matched_deletion as driver
from frontier_store import identity, save
from models import get_model


def reference(tmp_path):
    packages = dict(torch='x', transformers='x', numpy='x', scipy='x', shapiq='1.4.1')
    config = dict(model=get_model('qwen2b').manifest(), dimensions=[8,9,10], seeds=[0,1], retain_probability=.8,
                  local_gold='all masks', readout='intact top 128 + OTHER', code_version=1, batch_request=8,
                  dtype='torch.float16', package_versions=packages, hours=dict(hard=8), queue_sha256='qwen-queue')
    save(tmp_path/'protocol.json', config)
    save(tmp_path/'execution.json', dict(revision=config['model'], device='cuda', dtype=config['dtype']))
    return config


def test_wait_starts_only_after_final_commit_and_flags_failure(tmp_path, monkeypatch):
    folder, out = tmp_path/'ref', tmp_path/'out'
    save(folder/'clock.json', {'status':'running'})
    save(folder/'progress.json', {'stage':'writing final tables'})
    waits = []
    def advance(seconds):
        waits.append(seconds)
        save(folder/'progress.json', {'stage':'complete'})
        if len(waits) == 2:
            save(folder/'clock.json', {'status':'complete'})
    monkeypatch.setattr(driver.time, 'sleep', advance)
    driver.wait_for_qwen(folder, out)
    assert waits == [60, 60]
    save(folder/'clock.json', {'status':'time_limit'})
    with pytest.raises(RuntimeError, match='time_limit'):
        driver.wait_for_qwen(folder, out)


def test_same_reference_math_precision_and_packages(tmp_path, monkeypatch):
    cfg = reference(tmp_path)
    monkeypatch.setattr(driver, 'version', cfg['package_versions'].__getitem__)
    assert driver.reference_settings(tmp_path) == cfg
    for changes in (dict(readout='wrong'), dict(model=get_model('qwen').manifest()), dict(dtype='torch.bfloat16'),
                    dict(seeds=[1]), dict(batch_request=-1)):
        save(tmp_path/'protocol.json', cfg | changes)
        with pytest.raises(ValueError):
            driver.reference_settings(tmp_path)
    save(tmp_path/'protocol.json', cfg)
    monkeypatch.setattr(driver, 'version', lambda p: 'other')
    with pytest.raises(ValueError, match='environment'):
        driver.reference_settings(tmp_path)


def test_audit_actual_seed_draws_uses_native_position_indices():
    a = dict(case='p', d=2, replicate=1, fit_seed=7, validation=[0,1,1,3]*32,
             budgets=[2,4], include_proxy=True, positions=[0,2],
             anchors=[[50,60,70],[50,60,-1],[-1,60,70]])
    b = a | dict(positions=[1,3], anchors=[[1,2,3,4],[1,2,3,-1],[1,-1,3,4]])
    driver.audit_draws(a, b)
    bad_a = copy.deepcopy(a)
    bad_a['anchors'][-1][-1] = -1
    with pytest.raises(ValueError, match='Anchor'):
        driver.audit_draws(bad_a, b)
    with pytest.raises(ValueError, match='validation'):
        driver.audit_draws(a, b | {'validation':[3]*128})


@pytest.mark.parametrize('model_key', ['llama', 'gemma-base'])
def test_dispatch_both_models_inherits_qwen_batch_and_seeds_without_hours(tmp_path, monkeypatch, model_key):
    import frontier_proxy
    import matched_deletion_panel
    ref = driver.run_folder(tmp_path)
    config = reference(ref)
    save(ref/'clock.json', {'status':'complete'})
    save(ref/'progress.json', {'stage':'complete'})
    monkeypatch.setattr(driver, 'version', config['package_versions'].__getitem__)
    monkeypatch.setattr(frontier_proxy, 'warm_proxy', lambda:'1.9.0')
    cases = [{'id':'shared'}]
    manifest = dict(cases=cases, sha256=identity(cases), panel_sha256='shared-panel')
    monkeypatch.setattr(matched_deletion_panel, 'frozen_matched_queue', lambda *args:manifest)
    call = Mock()
    monkeypatch.setattr(driver, 'fit_panel', call)
    assert driver.main(['--model',model_key,'--work-dir',str(tmp_path)]) == 0
    out = driver.matched_folder(tmp_path, model_key)
    call.assert_called_once_with(tmp_path,out,ref,model_key,config,manifest)
    metadata = driver.read(out/'protocol.json')
    assert metadata['model'] == get_model(model_key).manifest()
    assert metadata['dtype'] == 'torch.float16'
    assert metadata['batch_request'] == 8
    assert metadata['seeds'] == [0,1]
    assert metadata['reference_protocol_sha256'] == identity(config)
    assert metadata['wall_time_limit_seconds'] is None and 'hours' not in metadata
    assert driver.read(ref/'protocol.json') == config
    if model_key == 'gemma-base':
        assert metadata['model']['model'] == 'google/gemma-4-E2B'


def test_full_worker_reuses_exact_collector_and_every_seed_at_reference_precision(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import assets
    import deletion_core.games
    import deletion_extended_fit
    import deletion_extended_report
    import model as loaders
    import torch

    out, ref = tmp_path/'matched', tmp_path/'qwen'
    cfg = reference(ref)
    case = dict(id='same', task='test', span_kind='whole_span', d=8, L=16,
                choice_ids=[25,30], positions=list(range(4,12)))
    cases = [case]
    manifest = dict(cases=cases, sha256=identity(cases), panel_sha256='joint')
    spec = get_model('gemma-base')
    def fake_model(path, device, dtype, spec):
        assert device=='cuda' and dtype=='float16' and spec.hub_id == 'google/gemma-4-E2B'
        return SimpleNamespace(dtype=torch.float16, device=device)
    monkeypatch.setattr(assets,'checkpoint_path',lambda work, name, download:tmp_path)
    monkeypatch.setattr(assets,'checkpoint_info',lambda path, name:(spec,spec.manifest()))
    monkeypatch.setattr(loaders,'NextTokenModel',fake_model)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'test gpu')
    def collect(model, item, root, batch):
        assert item == case and batch == 8
        path = root/'cases'/item['id']/'deletion'
        save(path/'condition.json',dict(d=item['d'], L=item['L'], native={'choice_ids':item['choice_ids']}))
        save(path/'intervention.json',dict(positions=item['positions']))
    monkeypatch.setattr(deletion_core.games,'collect',collect)
    seen = []
    def fit(source, dest, replicate, include_proxy):
        assert source == out/'cases/same/deletion' and include_proxy is True
        seen.append(replicate)
        design = dict(case='same', d=8, replicate=replicate, fit_seed=replicate, validation=[0]*128,
                      budgets=[64,96,128,160,192,224,240,256], include_proxy=True,
                      positions=list(range(8)), anchors=[[10]*8, [-1]*8])
        save(dest/'design.json', design)
        save(ref/'cases/same'/dest.name/'design.json', design)
        return dict(case='same', d=8, replicate=replicate, status='excluded',reason='constant model',
                    fits=[], displays=[], targets=[])
    monkeypatch.setattr(deletion_extended_fit,'fit_extended_case',fit)
    def report(root):
        assert driver.read(root/'cases/same/done.json')['seeds'] == [0,1]
        save(root/'report/counts.json',dict(committed_passages=1,queue_sha256=manifest['sha256'],
                                           jointly_scored_passages=0))
    monkeypatch.setattr(deletion_extended_report,'report_extended',report)
    driver.fit_panel(tmp_path,out,ref,'gemma-base',cfg,manifest)
    assert seen == [0,1]
    assert driver.read(out/'progress.json')['scored'] == 0
    assert driver.read(out/'progress.json')['completed'] == 1


def test_sealed_qwen_time_limit_is_usable(tmp_path):
    ref = tmp_path/'ref'
    save(ref/'clock.json', {'status':'time_limit', 'active':False})
    save(ref/'progress.json', {'stage':'fitting all methods'})
    driver.wait_for_qwen(ref,tmp_path/'out')


def test_shared_table_waits_retries_and_publishes_once(tmp_path, monkeypatch):
    import matched_deletion_table
    out = driver.matched_folder(tmp_path,'llama').parent
    ready = {'stage':'complete','panel_sha256':'p'}
    save(out/'llama/progress.json', ready)
    table = out/'report'
    def publish(work):
        for name in ('paper_by_budget.csv', 'paper_by_dimension_and_span.csv', 'passage_coverage.csv',
                     'paired_passage_fits.csv'):
            table.mkdir(exist_ok=True)
            (table/name).write_text('table')
        save(table/'counts.json', {'panel_sha256':'p'})
        return table
    builder = Mock(side_effect=[RuntimeError('test error'),None])
    monkeypatch.setattr(matched_deletion_table, 'build_table', builder)
    assert driver.publish_if_ready(tmp_path) is None
    builder.assert_not_called()
    save(out/'gemma-base/progress.json', ready)
    with pytest.raises(RuntimeError, match='test error'):
        driver.publish_if_ready(tmp_path)
    assert driver.read(out/'joint_report_status.json')['status'] == 'failed'
    assert all(driver.read(out/k/'progress.json') == ready for k in driver.MODELS)
    builder.side_effect = publish
    assert driver.publish_if_ready(tmp_path) == table
    assert driver.publish_if_ready(tmp_path) == table
    assert builder.call_count == 2
    assert driver.read(out/'joint_report_status.json') == {'status':'complete','panel_sha256':'p'}


def test_relaunch_completed_model_only_repairs_table(tmp_path, monkeypatch):
    save(driver.matched_folder(tmp_path,'llama')/'progress.json', {'stage':'complete','panel_sha256':'p'})
    run = Mock(side_effect=AssertionError('unexpected model run'))
    publish = Mock()
    monkeypatch.setattr(driver,'run',run)
    monkeypatch.setattr(driver,'publish_if_ready',publish)
    assert driver.main(['--model','llama','--work-dir',str(tmp_path)]) == 0
    run.assert_not_called()
    publish.assert_called_once_with(tmp_path)
