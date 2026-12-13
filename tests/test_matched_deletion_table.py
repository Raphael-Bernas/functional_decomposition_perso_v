import pandas as pd
import pytest

from frontier_store import identity, save
from matched_deletion_panel import completed_source
from matched_deletion_table import FRACTIONS, METHODS, PAPER_MODELS, build_table, read
from models import get_model


def outputs(work):
    base = work/'runs'
    shared = base/'deletion-matched-v1'
    source = base/'deletion-extended-v1/qwen2b'
    rows = [dict(id=case,d=8,span_kind='whole_span',text=case,mutable_span=[0,1],task='test')
            for case in ('one','two','flat','other')]
    for model in PAPER_MODELS:
        root = source if model == 'qwen2b' else shared/model
        cases = rows if model == 'qwen2b' else rows[:3]
        digest = identity(cases)
        report = root/'report'
        report.mkdir(parents=True)
        queue = dict(cases=cases,sha256=digest)
        extras = {}
        if model != 'qwen2b':
            panel = read(shared/'design/panel.json')
            queue['panel_sha256'] = panel['sha256']
            extras = dict(panel_sha256=panel['sha256'],wall_time_limit_seconds=None,
                          reference_protocol_sha256=panel['source']['protocol_sha256'])
        save(root/'queue.json', queue)
        save(root/'protocol.json', dict(model=get_model(model).manifest(), dimensions=[8,9,10],
             seeds=[0,1], readout='intact top 128 + OTHER', local_gold='all masks', batch_request=16,
             retain_probability=.8, queue_sha256=digest, **extras))
        if model == 'qwen2b':
            save(root/'clock.json', {'status':'complete'})
        save(root/'progress.json', {'stage':'complete','completed':len(cases)})
        save(report/'counts.json', {'queue_sha256':digest})
        coverage, fits = [], []
        for i, row in enumerate(cases):
            cid = row['id']
            status = 'excluded' if model=='gemma-base' and cid=='flat' else 'scored'
            coverage.append(dict(case=cid,d=8,span_kind='whole_span',status=status))
            save(root/'cases'/cid/'done.json', dict(case=cid,d=8,seeds=[0,1]))
            if status == 'scored':
                for rep in [0,1]:
                    for frac in FRACTIONS:
                        for m in METHODS:
                            fits.append(dict(case=cid,d=8,span_kind='whole_span',method=m,budget=frac*16,
                                budget_fraction=frac/16, queries=frac+rep, nonzero=2+2*rep,
                                replicate=rep, in_joint_comparison=True, audit_r2=i*.4+rep*.2))
        pd.DataFrame(coverage).to_csv(report/'passages.csv',index=False)
        pd.DataFrame(fits).to_csv(report/'seed_fits.csv',index=False)
        if model=='qwen2b':
            _, ref = completed_source(root)
            panel = dict(cases=rows[:3],excluded=[{'case':'other'}],source=ref,
                         tokenizers={m:get_model(m).revision for m in PAPER_MODELS},schema=1)
            save(shared/'design/panel.json', dict(panel,sha256=identity(panel)))
    return shared


def test_three_models_share_passages_and_seeds(tmp_path):
    shared = outputs(tmp_path)
    report = build_table(tmp_path)
    counts = read(report/'counts.json')
    assert (counts['qwen_completed'],counts['tokenizer_excluded'],counts['planned_passages'],
            counts['scored_in_all_three'],counts['excluded_from_all_three_tables']) == (4,1,3,2,1)
    frame = pd.read_csv(report/'paper_by_dimension_and_span.csv')
    assert set(frame.model) == set(PAPER_MODELS)
    assert set(frame.passages) == {2} and set(frame.excluded_passages) == {1}
    assert len(frame) == len(METHODS)*len(FRACTIONS)*3
    assert (frame.mean_r2-.3).abs().max() < 1e-10
    assert frame.sd_r2.iloc[0] == pytest.approx((.4**2/2)**.5)
    assert frame[frame.budget_fraction.eq(.25)].median_queries.tolist() == [4.5]*21
    assert set(frame.median_nonzero_terms) == {3}
    assert set(pd.read_csv(report/'paired_passage_fits.csv').case) == {'one','two'}
    fits = shared/'llama/report/seed_fits.csv'
    orig = pd.read_csv(fits)
    pd.concat([orig.iloc[1:],orig.iloc[1:2]]).to_csv(fits, index=False)
    with pytest.raises(ValueError,match='duplicate'):
        build_table(tmp_path)
    assert read(report/'counts.json') == counts


def test_provenance_and_unfinished_jobs_rejected(tmp_path):
    shared = outputs(tmp_path)
    root = shared/'gemma-base'
    save(root/'progress.json',dict(stage='working'))
    with pytest.raises(ValueError,match='not finished'):
        build_table(tmp_path)
    save(root/'progress.json',dict(stage='complete'))
    path = root/'protocol.json'
    save(path,dict(read(path),model=get_model('gemma').manifest()))
    with pytest.raises(ValueError,match='pinned model'):
        build_table(tmp_path)


def test_time_limit_rebuilds_isolated_report_from_verified_receipts(tmp_path, monkeypatch):
    from matched_deletion_table import qwen_report_view

    shared = outputs(tmp_path)
    source = tmp_path/'runs/deletion-extended-v1/qwen2b'
    stamp = read(shared/'design/panel.json')['source']
    save(source/'clock.json', dict(status='time_limit',active=False))
    save(source/'progress.json', dict(stage='fitting all methods'))
    count = source/'report/counts.json'
    save(count, dict(stale=True))
    def rebuild(view):
        assert view.parent == shared/'design' and not (view/'report').exists()
        for name in ('queue.json','protocol.json','cases'):
            assert (view/name).resolve() == (source/name).resolve()
        save(view/'report/counts.json',dict(committed_passages=stamp['completed'],queue_sha256=stamp['queue_sha256']))
    monkeypatch.setattr('matched_deletion_table.report_extended',rebuild)
    with qwen_report_view(source, shared/'design', stamp) as view:
        assert read(view/'progress.json')['source_stop']=='time_limit'
    assert not view.exists() and read(count)=={'stale':True}
    assert read(source/'progress.json')['stage']=='fitting all methods'
    save(source/'clock.json', dict(status='time_limit',active=True))
    with pytest.raises(ValueError,match='not finalized'), qwen_report_view(source, shared/'design',stamp):
        pass
