import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from frontier_store import identity, save
from models import PAPER_MODELS
from replication_report import METHODS, FRACTIONS, FIXED, TARGET_LABEL, build_report, summarize, passage_metrics, paired_differences


def test_target_selector_charges_inputs_and_averages_ratios_within_seed():
    rows = []
    for case in ('one','two'):
        for method in ('centered','kernel'):
            for rep in (0, 1):
                for b in (128,224,240):
                    q = (100 if rep==0 else 200) if b>128 else 50
                    terms = 20 if rep==0 else 80
                    ok = b>128 and (case=='one' or method=='kernel' or rep==0)
                    r2 = (.93 if ok else .86)
                    rows.append(dict(case=case, model='llama', task='arc_easy', span_kind='window_in_context',
                        d=8, method=method,budget_fraction=b/256,budget=b,replicate=rep,queries=q,nonzero=terms+(b==240),
                        audit_r2=r2, terms_per_evaluation=(terms+(b==240))/q,local_tv=.1,uniform_r2=.3,
                        audit_r2_p65=.65,audit_r2_p90=.96))
    p = passage_metrics(pd.DataFrame(rows))
    sel=p[p.condition.eq(TARGET_LABEL)]
    row=sel[sel.method.eq('centered')].iloc[0]
    assert len(sel)==3 and row['case']=='one'
    assert row.terms_per_evaluation==pytest.approx(.3) and row.queries==150 and row.nonzero==50
    assert (p.condition==FIXED).sum()==2*2*3
    diff=paired_differences(p)
    assert diff[diff.condition.eq(TARGET_LABEL)].paired.item()==1
    coverage=pd.DataFrame({'case':['one','two','pending'],'scored_in_all_three':[True,True,False]})
    summary=summarize(p,coverage)
    row=summary[(summary.model=='llama') & (summary.method=='centered') & (summary.condition==TARGET_LABEL)].iloc[0]
    assert row.planned==3 and row.scored_all_models==2 and row.scored==1
    assert np.isnan(row.queries_std)
    assert summary.loc[summary.method.eq('proxyshap'),'scored'].eq(0).all()


def test_partial_manifest_report_without_inference(tmp_path):
    case=dict(id='p', d=8,task='arc_easy',span_kind='window_in_context')
    panel=dict(cases=[case]);panel['sha256']=identity(panel)
    (tmp_path/'llama/cases/p').mkdir(parents=True)
    save(tmp_path/'design/panel.json',panel)
    out=build_report(tmp_path)
    assert json.loads((out/'counts.json').read_text())['fully_scored_three_models']==0
    coverage=pd.read_csv(out/'coverage.csv')
    assert coverage.iloc[0]['llama']=='partial'
    assert coverage.iloc[0]['qwen2b']=='pending'
    bad={**panel,'cases':[dict(case,d=9)]}
    with pytest.raises(ValueError,match='original frozen panel'):
        build_report(tmp_path,bad)
