import json

import pytest

from compact_plan import compact_workload, GROUP_PANEL, LAW_PANEL
from scaling_data import SMALL_GROUPINGS, TARGET_LENGTHS, condition_specs
from scaling_plan import STRESS


def saved_pilot(root, *, n=5):
    cases=[]
    rates=[]
    for length in TARGET_LENGTHS:
        case=dict(task='multirc',target_d=length,geometry={s:{'d':length} for s in ('gemma','qwen','llama')})
        cases.append(case|dict(id=f'cal{length}',passage_id=f'pcal{length}',split='calibration'))
        path=root/'cases'/f'cal{length}'/'native_interpreto.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(status='ok',case_wall_seconds=180,runtime_seconds=11)))
        for kind,rate in [('ordinary',1200),('matched',600)]+([('stress',3600)] if length==128 else []):
            rates.append(dict(target_d=length,panel=kind,values=[rate]))
        for j in range(n):
            g=case['geometry'] if length!=128 else {s:{'d':128 if idx==j else 127}
                                                   for idx,s in enumerate(('gemma','qwen','llama'))}
            cases.append(case|dict(id=f'e{length}_{j}',passage_id=f'p{length}_{j}',geometry=g,
                                   split='evaluation',task='multirc' if j==0 else 'race'))
    manifest=dict(tokenizer_names=['gemma','llama','qwen'],cases=cases)
    previous=dict(status='minimum_exceeds_limit',cases=[],minimum_total_hours=199.12,
                  pilot_seconds=7.08*3600,study_overhead_allowance_seconds=255,
                  hard_hours=72,forecast_safety_factor=1.25,measured_seconds=rates,
                  manifest_sha256='xyz',code={'scaling.py':'same'},config={'coalitions':1024})
    return manifest,previous


def test_compact_is_shared_outcome_blind_paired_and_matches_independent_price(tmp_path):
    manifest,previous=saved_pilot(tmp_path)
    result=compact_workload(manifest,previous,tmp_path)
    assert result==compact_workload(manifest,previous,tmp_path) and result['status']=='ready'
    assert all(result[k]==previous[k] for k in ('code','config','manifest_sha256','hard_hours'))
    assert previous['status']=='minimum_exceeds_limit' and not previous['cases']
    assert 0<result['estimated_total_hours']<=50
    assert result['estimated_study_hours']+7.08==pytest.approx(result['estimated_total_hours'])
    probes={c['id']:c for c in manifest['cases']}
    # Exactly three distinct evaluation passages are necessary in this fixture.
    assert sorted(result['exact_128_position_cases'].values())==[['e128_0'],['e128_1'],['e128_2']]
    assert set(result['passages_by_target_length'])==set(TARGET_LENGTHS)
    assert min(result['passages_by_target_length'].values())>=2
    assert result['paired_panels_by_passage']['matched_four_laws']>=2
    assert len(result['planned_short_groupings'])==len(SMALL_GROUPINGS)==16
    assert [j['target_d'] for j in result['cases'][:8]]==[8,128,32,64,16,96,128,128]
    seconds=0
    count=0
    for j in result['cases']:
        case=probes[j['case_id']]
        assert case['split']=='evaluation'
        specs={tuple(s) for s in j['specs']}
        assert set(j)=={'case_id','passage_id','target_d','task','specs'}
        assert STRESS in specs and specs<=set(condition_specs(case)) and len(specs)==len(j['specs'])
        seconds+=180
        seconds+=sum(3600 if spec==STRESS and j['target_d']==128 else 1200 for spec in specs)
        count+=len(specs)
    assert count==result['condition_count']
    assert result['estimated_total_hours']==pytest.approx(7.08+(1.25*seconds+255)/3600)
    assert result['unallocated_forecast_hours']==pytest.approx(50-result['estimated_total_hours'])


def test_refuse_minimum_then_admit_exact_boundary_without_dropping_conditions(tmp_path):
    manifest,previous=saved_pilot(tmp_path)
    rejected=compact_workload(manifest,previous,tmp_path,target_hours=8)
    assert rejected['status']=='minimum_exceeds_limit' and rejected['cases']==[]
    minimum=rejected['minimum_total_hours']
    result=compact_workload(manifest,previous,tmp_path,target_hours=minimum+1e-8)
    assert result['status']=='ready' and result['condition_count']==8+len(set(GROUP_PANEL+LAW_PANEL))
    assert result['paired_panels_by_passage']['matched_four_laws']==1
    assert sum(result['passages_by_target_length'].values())==8


def test_reject_incomplete_lengths_and_unfunded_exact_cell(tmp_path):
    manifest,previous=saved_pilot(tmp_path)
    incomplete=dict(manifest,cases=[c for c in manifest['cases'] if c['id']!='e128_2'])
    with pytest.raises(ValueError,match='128-position evaluation'):
        compact_workload(incomplete,previous,tmp_path)
    (tmp_path/'cases'/'cal8'/'native_interpreto.json').write_text('{"status":"failed"}')
    with pytest.raises(ValueError,match='successful native calibration'):
        compact_workload(manifest,previous,tmp_path)


def test_calibration_rate_requires_positive_observation_and_unique_passage(tmp_path):
    manifest,previous=saved_pilot(tmp_path)
    previous['measured_seconds'][0]['values']=[0.]
    with pytest.raises(ValueError,match='cost class'):
        compact_workload(manifest,previous,tmp_path)
    manifest,previous=saved_pilot(tmp_path)
    manifest['cases'][1]['passage_id']=manifest['cases'][0]['passage_id']
    with pytest.raises(ValueError,match='distinct passages'):
        compact_workload(manifest,previous,tmp_path)
