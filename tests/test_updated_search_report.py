import json
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier_store import identity, save
from models import PAPER_MODELS
from updated_search_report import BUDGETS, EPSILONS, FIXED, METHODS, SEARCHES, TARGET, build_report


def prepare(root, label='original'):
    cases = [dict(id=f'{label}-{i}', d=8, task='race', span_kind='position') for i in range(3)]
    coverage = [dict(case=c['id'], d=8, task=c['task'], span_kind=c['span_kind'],
                     **{m:'scored' for m in PAPER_MODELS}, scored_in_all_three=True) for c in cases]
    coverage.append(dict(case=label+'-missing',d=9,task='multirc',span_kind='position',
                         **{m:'undefined' for m in PAPER_MODELS},scored_in_all_three=False))
    return SimpleNamespace(cases=cases,coverage=coverage,panel_sha256=label,name=label,planned_count=4)


def write_seeds(root, panel):
    for i,c in enumerate(panel.cases):
        for model in PAPER_MODELS:
            for rep in (0,1):
                if i == 2 and model == 'llama' and rep == 1:
                    continue
                fits = []
                for m in METHODS:
                    for j, frac in enumerate(BUDGETS):
                        # Different cheapest passing budgets per seed. No target hits on proxy's second seed.
                        passed = j >= 1+rep and (m != 'proxyshap' or rep == 0)
                        q = 6+10*rep+j+i
                        terms = 3+i
                        fits.append(dict(method=m,budget=int(frac*256),budget_fraction=frac,
                                         queries=q,nonzero=terms,order=2,audit_r2=.91 if passed else .82,
                                         uniform_r2=.4,audit_r2_p65=.5,audit_r2_p90=.6,local_tv=.01))
                native = [dict(method=m,epsilon=eps,reached=(eps != .01 or rep == 0),
                               fit_queries=30,n_terms=4,computed=5,nonzero=4,reached_order=2,
                               audit_r2=.94,local_tv=.02,uniform_r2=.5,anchor_r2=.99)
                          for m in SEARCHES for eps in EPSILONS]
                shard = dict(case=c['id'],cohort=panel.name,panel_sha256=panel.panel_sha256,
                             model=model,d=8,replicate=rep,task=c['task'],span_kind=c['span_kind'],
                             fits=fits,native=native)
                save(root/panel.name/model/'cases'/c['id']/f'seed-{rep}'/'result.json',
                     shard | dict(result_sha256=identity(shard)))


def test_all_methods_matched_and_target_selection(tmp_path):
    panel = prepare(tmp_path)
    write_seeds(tmp_path,panel)
    path = build_report(tmp_path, {panel.name:panel})
    tab = pd.read_csv(path/'original/paper.csv').query("model == 'llama'")
    assert len(tab) == 11*9
    assert (tab.updated_all_three == 2).all() and (tab.source_planned == 4).all()
    tgt = tab.loc[tab.condition.eq(TARGET)].set_index('method')
    assert tgt.loc['proxyshap','scored'] == 0
    assert tgt.loc['centered','scored'] == 2
    # Passage 0 costs 7 and 18, passage 1 costs 8 and 19.
    assert tgt.loc['centered','queries_mean'] == 13
    assert tgt.loc['centered','queries_std'] == pytest.approx(2**-.5)
    assert tgt.loc['centered','terms_per_evaluation_mean'] == pytest.approx((3/7+3/18+4/8+4/19)/4)
    assert tgt.loc['centered','audit_r2_median'] == pytest.approx(.91)
    assert len(pd.read_csv(path/'original/seed_fits.csv.gz')) == 2*3*2*88
    native = pd.read_csv(path/'native.csv').query("model == 'llama' and method == 'vin_centered'")
    assert list(native[native.epsilon.eq(.01)].scored) == [2,0]
    assert list(native[native.epsilon.eq(.05)].scored) == [2,2]
    pair = pd.read_csv(path/'paired.csv').query("search == 'parent_centered' and model == 'llama'")
    row = pair[pair.condition.eq(TARGET)].set_index('comparator')
    assert tuple(row.loc['proxyshap',['paired','search_scored','comparator_scored']]) == (0,2,0)
    assert row.loc['kernel','paired'] == 2 and row.loc['kernel','fewer_queries'] == 0
    cov = pd.read_csv(path/'coverage.csv').set_index('case')
    assert cov.loc['original-2','llama_updated_seeds'] == 1
    assert not cov.loc['original-2','updated_all_three']
    counts = json.loads((path/'counts.json').read_text())
    assert counts['original']['source_scored_all_three'] == 3


def test_partial_cohorts_and_invalid_replacement(tmp_path):
    panels = {p:prepare(tmp_path,p) for p in ('original','replication')}
    write_seeds(tmp_path,panels['original'])
    out = build_report(tmp_path,panels)
    previous = (out/'counts.json').read_bytes()
    empty = pd.read_csv(out/'replication/paper.csv')
    assert not empty.scored.any()
    shard_path = tmp_path/'original'/'llama'/'cases'/'original-0'/'seed-1'/'result.json'
    shard = json.loads(shard_path.read_bytes())
    shard['fits'][-1] = shard['fits'][0]
    shard.pop('result_sha256')
    save(shard_path, shard | dict(result_sha256=identity(shard)))
    with pytest.raises(ValueError,match='invalid fixed-budget'):
        build_report(tmp_path,panels)
    assert previous == (out/'counts.json').read_bytes()


def test_available_single_model_seeds_count_before_the_joint_table(tmp_path):
    panel = prepare(tmp_path, 'replication')
    write_seeds(tmp_path, panel)
    delayed = panel.cases.pop(0)
    panel.coverage[0].update(llama='pending', **{'gemma-base':'partial'}, scored_in_all_three=False)
    out = build_report(tmp_path, {panel.name:panel})
    row = pd.read_csv(out/'coverage.csv').set_index('case').loc[delayed['id']]
    assert row.qwen2b_updated_seeds == 2 and row.llama_updated_seeds == 0
    assert not row.updated_all_three
    counts = json.loads((out/'counts.json').read_bytes())['replication']
    assert counts['source_scored_by_model'] == {'qwen2b':3, 'llama':2, 'gemma-base':2}
    assert counts['updated_all_three'] == 1
    assert delayed['id'] not in set(pd.read_csv(out/'replication/seed_fits.csv.gz').case)
