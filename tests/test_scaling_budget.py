import pytest

from run import save_json
from scaling_plan import ORDINARY, STRESS, _reserve_cases, freeze, measured_specs, scheduled


def case(name, split, d, **geometry):
    models = geometry or {s:d for s in ('gemma', 'qwen', 'llama')}
    return dict(id=name, passage_id=name, task='multi', split=split, target_d=d,
                geometry={k:dict(d=v) for k,v in models.items()})


def pilot(directory, bucket=128, physical_rows=5):
    cid = f'cal-{bucket}'
    item = case(cid,'calibration',bucket)
    root = directory/'cases'/cid
    for spec in measured_specs(item):
        save_json(root/'--'.join(spec)/'wall.json',
                  dict(wall_seconds=1000 if bucket==128 and spec==STRESS else 2))
    save_json(root/'native_interpreto.json',dict(status='ok',runtime_seconds=2,case_wall_seconds=4))
    if bucket==128:
        stress = root/'--'.join(STRESS)
        save_json(stress/'condition.json',dict(status='ok',d=128,d_prime=128))
        for m in ('lattice','spex'):
            for r in range(1,6):
                row = dict(status='FitExpired',method=m,order=r,cost={'model_rows':physical_rows},seconds=100)
                save_json(stress/f'{m}-{r}.json',row)
    return item


def test_extended_cost_charged_once_and_zero_queries_cannot_certify_large_dimension(tmp_path):
    ref = pilot(tmp_path)
    ev = case('test','evaluation',128)
    manifest = dict(cases=[ref,ev],tokenizer_names=list(ev['geometry']))
    known_time = 1000 + 2 + 2 + 4
    data = freeze(manifest,tmp_path,known_time)
    job = data['cases'][0]
    assert data['schedule_tier']=='full' and job['specs'].count(list(STRESS))==1
    assert list(ORDINARY) in job['specs']
    assert data['estimated_study_hours'] == pytest.approx(1.25*(1000+2*(len(job['specs'])-1)+4)/3600)
    assert data['high_dimension_successes']=={'lattice':0,'spex':0}
    assert data['paired_128_pilot_orders']==[] and data['high_dimension_advisory']
    assert len(data['high_dimension_pilot'])==10
    pilot(tmp_path,physical_rows=0)
    data=freeze(manifest,tmp_path,known_time)
    assert data['status']=='no_measured_128_fit' and not data['cases']


def test_pilot_only_legacy_cost_is_paid_once_and_pairs_require_same_order(tmp_path):
    ref=pilot(tmp_path)
    ev=case('test','evaluation',128)
    manifest=dict(cases=[ref,ev],tokenizer_names=list(ev['geometry']))
    stress=tmp_path/'cases'/ref['id']/'--'.join(STRESS)
    raw=freeze(manifest,tmp_path,1018)
    for r in (1,5):
        save_json(stress/f'lattice_legacy-{r}.json',dict(action_seconds=90))
    for method,order in [('lattice',2),('spex',2),('spex',3)]:
        save_json(stress/f'{method}-{order}.json',dict(method=method,order=order,status='ok',effective_degree=1,
                  cost=dict(model_rows=3),seconds=30,scores=dict(fresh=dict(r2=.90))))
        (stress/f'{method}-{order}-pred.npz').touch()
    adjusted=freeze(manifest,tmp_path,1018)
    assert adjusted['pilot_seconds']==raw['pilot_seconds']==1018
    assert adjusted['pilot_legacy_validation_seconds']==180
    assert adjusted['study_overhead_allowance_seconds']==raw['study_overhead_allowance_seconds']==10
    assert (raw['estimated_study_hours']-adjusted['estimated_study_hours'])*3600==pytest.approx(180*1.25)
    assert adjusted['paired_128_pilot_orders']==[2]
    assert adjusted['paired_128_uncapped_spex_orders']==[] and adjusted['passages_by_target_length']=={128:1}


def test_incomplete_or_nominal_high_dimensional_calibration_never_freezes(tmp_path):
    item=pilot(tmp_path)
    m=dict(cases=[item,case('test','evaluation',128)],tokenizer_names=list(item['geometry']))
    directory=tmp_path/'cases'/item['id']/'--'.join(STRESS)
    for geometry in (dict(status='ok',d=128,d_prime=6), dict(status='FitLimit',d=128,d_prime=0)):
        save_json(directory/'condition.json',geometry)
        with pytest.raises(ValueError,match='independent token positions'):
            freeze(m,tmp_path,1200)
    save_json(directory/'condition.json',dict(status='ok',d=128,d_prime=128))
    save_json(directory/'spex-4.json',dict(method='spex',order=4,status='backend_crashed',cost={'model_rows':0},seconds=20))
    with pytest.raises(ValueError,match='Unexpected'):
        freeze(m,tmp_path,1200)
    save_json(directory/'spex-4.json',dict(method='spex',order=4,status='ok',cost={'model_rows':14},seconds=20))
    with pytest.raises(ValueError,match='Missing predictions'):
        freeze(m,tmp_path,1200)


def test_minimum_selects_the_common_128_example_and_preserves_every_small_cell():
    cases = [case('only-gemma','evaluation',128,gemma=128,llama=127,qwen=127),
             case('all-three','evaluation',128)]
    selected=_reserve_cases({128:cases},['gemma','qwen','llama'],{'only-gemma':5,'all-three':7})
    assert [c['id'] for c in selected]==['all-three']
    small=case('short','evaluation',16)
    assert scheduled(small,coverage='balanced_long')==scheduled(small)
    full=scheduled(cases[0])['specs']
    reduced=scheduled(cases[0],coverage='balanced_long')['specs']
    assert {tuple(s) for s in full if s[0]=='all' or s[2]=='position'}<={tuple(s) for s in reduced}
    assert len(reduced)<len(full) and {s[2] for s in reduced}=={s[2] for s in full}


def test_frozen_candidate_uses_the_feasible_shared_schedule_or_declines_entire_study(tmp_path):
    p=pilot(tmp_path)
    test=case('t','evaluation',128)
    m=dict(cases=[p,test],tokenizer_names=list(test['geometry']))
    estimates=freeze(m,tmp_path,1008)['candidate_forecasts']
    curves={x['tier']:x['minimum_total_hours'] for x in estimates}
    between=(curves['full']+curves['balanced_long'])/2
    result=freeze(m,tmp_path,1008,target_hours=between,hard_hours=between)
    assert result['status']=='ready' and result['schedule_tier']=='balanced_long'
    assert result['estimated_total_hours']<=between and result['cases']==[scheduled(test,coverage='balanced_long')]
    too_short=curves['balanced_long']*.99
    refused=freeze(m,tmp_path,1008,target_hours=too_short,hard_hours=too_short)
    assert refused['status']=='minimum_exceeds_limit' and refused['cases']==[]
