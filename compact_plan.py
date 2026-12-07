"""Price a sparse paired production design from a completed Gemma calibration."""
from collections import Counter, defaultdict
from pathlib import Path

from interventions import DONOR_LAWS
from scaling_data import SMALL_GROUPINGS, TARGET_LENGTHS, condition_specs
from scaling_plan import STRESS, _cost_class, _elapsed, _reserve_cases
from scaling import read_json


def _matched(group, law='mask'):
    return ('matched', law, group, 'standard')


LAW_PANEL = tuple(_matched('position', law) for law in DONOR_LAWS)
GROUP_PANEL = tuple(_matched(group) for group in ('position', 'word', 'syntax', 'agreed_potential', 'random_matched'))
ALL_LAWS = tuple(('all', law, 'position', 'standard') for law in DONOR_LAWS[:3])
DENSE = ('all', 'mask', 'position', 'full_control')


def compact_workload(manifest, previous, pilot_dir, target_hours=50.):
    """Return a production-compatible plan. The time target includes the Gemma pilot.

    Reads saved duration measurements only. Does not read evaluation outputs, write
    checkpoints, change the production fit configuration, or perform inference.
    """
    pilot_dir = Path(pilot_dir)
    target_hours = _elapsed(target_hours, 'target hours')
    hard = _elapsed(previous['hard_hours'], 'original hard limit')
    if not 0 < target_hours <= hard <= 72:
        raise ValueError('Require a positive planning target within the original 72-hour maximum.')
    spent = _elapsed(previous['pilot_seconds'], 'calibration wall time')
    overhead = _elapsed(previous['study_overhead_allowance_seconds'], 'production startup')
    factor = _elapsed(previous['forecast_safety_factor'], 'production contingency')
    if factor < 1:
        raise ValueError('Invalid pilot contingency')
    rates = {}
    for entry in previous['measured_seconds']:
        key = entry['target_d'], entry['panel']
        times = [_elapsed(v, key) for v in entry['values']]
        if not times or min(times) == 0 or key in rates:
            raise ValueError(f'Invalid or repeated Gemma cost class {key}')
        rates[key] = max(times)
    native = {}
    pools = defaultdict(list)
    if set(manifest['tokenizer_names']) != {'qwen','llama','gemma'}:
        raise ValueError('Require the original three-model passage manifest')
    if len({c['passage_id'] for c in manifest['cases']}) != len(manifest['cases']):
        raise ValueError('Calibration and evaluation must use distinct passages')
    for case in manifest['cases']:
        length = case['target_d']
        if case['split']=='calibration':
            value = read_json(pilot_dir/'cases'/case['id']/'native_interpreto.json')
            if value.get('status')!='ok':
                raise ValueError(f'Missing successful native calibration at length {length}')
            sec = _elapsed(value.get('case_wall_seconds',value.get('runtime_seconds')), 'native Interpreto')
            native[length] = max(sec,native.get(length,0.))
        elif case['split']=='evaluation':
            pools[length].append(case)
    if set(pools)!=set(TARGET_LENGTHS) or set(native)!=set(TARGET_LENGTHS):
        raise ValueError('Require calibrated timings and evaluation passages for all six lengths')
    for length in TARGET_LENGTHS:
        # A learned pilot grouping can yield fewer groups than other matched
        # partitions. Keep the original positional-cost floor for that class.
        rates[length,'matched'] = max(rates[length,'matched'],rates[length,'ordinary'])
    base = spent + overhead
    ceiling = target_hours * 3600.
    by_case = {c['id']:c for length in TARGET_LENGTHS for c in pools[length]}
    allowable = {i:condition_specs(c) for i,c in by_case.items()}
    chosen = defaultdict(set)
    nominal = 0.

    def incremental(case, specs):
        existing = chosen.get(case['id'],set())
        extra = set(specs) - existing
        if not extra:
            return 0.
        if not extra.issubset(allowable[case['id']]):
            raise ValueError(f'Unsupported condition for {case["id"]}: {extra}')
        length = case['target_d']
        return (0. if existing else native[length]) + sum(rates[length,_cost_class(case,s)] for s in sorted(extra))

    def include(case, specs, required=False):
        nonlocal nominal
        price = incremental(case, specs)
        if required or base + factor*(nominal+price) <= ceiling:
            nominal += price
            chosen[case['id']].update(specs)
            return True
        return False

    # Reserve same-passage all-position comparisons across lengths and exact
    # per-tokenizer 128 positions. The three exact-128 passages can differ.
    reserve = _reserve_cases(pools, manifest['tokenizer_names'],
                             {i:incremental(c,[STRESS]) for i,c in by_case.items()})
    for case in reserve:
        include(case,[STRESS],required=True)
    # Anchor donor and grouping contrasts on the very same short passage.
    # All four donors use identical contextual-eligible positions.
    contrasts = LAW_PANEL + GROUP_PANEL
    short = min((c for c in reserve if c['target_d']<=16),
                key=lambda c:incremental(c,contrasts))
    include(short, contrasts, required=True)
    minimum = base + factor*nominal
    metadata = {k:v for k,v in previous.items() if k in (
        'pilot_seconds','pilot_legacy_validation_seconds','study_overhead_allowance_seconds',
        'high_dimension_pilot','paired_128_pilot_orders','paired_128_uncapped_spex_orders',
        'high_dimension_advisory','high_dimension_successes','measured_seconds',
        'forecast_safety_factor','manifest_sha256','code','config','hard_hours')}
    metadata.update(schedule_tier='compact_paired_v1', target_hours=target_hours,
                    original_minimum_total_hours=previous['minimum_total_hours'],
                    minimum_total_hours=minimum/3600, native_seconds_by_length=native,
                    available_nominal_production_hours=max(0.,(ceiling-base)/factor/3600))
    if minimum > ceiling:
        return metadata | dict(status='minimum_exceeds_limit',cases=[])

    def replicate(length):
        available = [c for c in pools[length] if c['id'] not in chosen]
        if not available:
            return False
        sources = Counter(c['task'] for c in pools[length] if c['id'] in chosen)
        case = min(available,key=lambda c:(sources[c['task']], c['task']!='multirc'))
        return include(case,[STRESS])

    for length in TARGET_LENGTHS:
        if sum(c['id'] in chosen for c in pools[length])<2:
            replicate(length)

    # Use within-passage blocks so every optional contrast has its own control.
    # Select a second panel near 64 when affordable, otherwise another length.
    other = None
    for length in (64,32,96,16,8,128):
        available = [c for c in pools[length] if c['id'] in chosen and c['id']!=short['id']]
        if available and include(available[0],contrasts):
            other = available[0]
            break
    for case in [short]+([other] if other else []):
        include(case,ALL_LAWS)
        include(case,[DENSE])

    # Add fixed-d' comparisons at two lengths as a pair when possible. All
    # retained contiguous groups have positional and same-donor controls.
    for width in (8,16,32):
        eligible = [next(c for c in pools[length] if c['id'] in chosen)
                    for length in (32,64,96,128) if length>width]
        spec = ('all','mask',f'contiguous_{width}','standard')
        pair = eligible[:2]
        price = sum(incremental(c,[spec]) for c in pair)
        if base + factor*(nominal+price) <= ceiling:
            for case in pair:
                include(case,[spec])

    # One short mask-law screen covers the original 16 grouping methods when
    # affordable. Secondary groups follow the replicated comparisons.
    for group in SMALL_GROUPINGS:
        include(short,[_matched(group)])

    # Spend remaining budget on independent prompts before widening the same
    # passage again. Favor underrepresented lengths and never add partial fits.
    for _ in range(max(map(len,pools.values()))):
        before=len(chosen)
        for length in sorted(TARGET_LENGTHS,key=lambda n:sum(c['id'] in chosen for c in pools[n])):
            replicate(length)
        if len(chosen)==before:
            break
    # If Gemma was unusually fast, extend within-passage contrasts on the
    # funded sample. Keep each complete control block together.
    for length in TARGET_LENGTHS:
        for case in pools[length]:
            if case['id'] in chosen and case not in (short,other):
                include(case,contrasts)
                include(case,ALL_LAWS)
                include(case,[DENSE])

    jobs=[]
    coverage=Counter()
    reserved_ids={c['id'] for c in reserve}
    length_order=(8,128,32,64,16,96)
    rounds=Counter()
    launch_order={}
    for i,c in by_case.items():
        if i not in chosen:
            continue
        # Cover the full length range and all mandatory exact-128 passages
        # before running extra independent passages in any one stratum.
        extra, length=i not in reserved_ids,c['target_d']
        launch_order[i]=(extra,rounds[extra,length],length_order.index(length))
        rounds[extra,length]+=1
        specs=[s for s in allowable[i] if s in chosen[i]]
        jobs.append(dict(case_id=i,passage_id=c['passage_id'],task=c['task'],target_d=c['target_d'],
                         specs=[list(s) for s in specs]))
        for name,panel in (('matched_four_laws',LAW_PANEL),('matched_five_groupings',GROUP_PANEL),
                           ('three_all_token_laws',ALL_LAWS),('density_pair',(STRESS,DENSE))):
            if set(panel)<=chosen[i]:
                coverage[name]+=1
    jobs.sort(key=lambda job:launch_order[job['case_id']])
    counts=Counter(j['target_d'] for j in jobs)
    exact={name:[c['id'] for c in pools[128] if c['id'] in chosen and c['geometry'][name]['d']==128]
           for name in manifest['tokenizer_names']}
    total=base+factor*nominal
    return metadata | dict(status='ready',estimated_total_hours=total/3600,
        estimated_study_hours=(total-spent)/3600,selected_minimum_total_hours=minimum/3600,
        nominal_condition_and_native_hours=nominal/3600,unallocated_forecast_hours=(ceiling-total)/3600,
        passages_by_target_length=dict(counts),exact_128_position_cases=exact,
        paired_panels_by_passage={k:coverage[k] for k in ('matched_four_laws','matched_five_groupings',
                                                          'three_all_token_laws','density_pair')},
        planned_short_groupings=[g for g in SMALL_GROUPINGS if _matched(g) in chosen[short['id']]],
        condition_count=sum(len(j['specs']) for j in jobs),cases=jobs)
