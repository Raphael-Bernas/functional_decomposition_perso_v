"""One common, outcome-blind workload derived from elapsed Gemma calibration time."""
from collections import Counter, defaultdict
from pathlib import Path
import math

from run import read_json, seed_for
from scaling_data import condition_specs


STRESS = ('all', 'mask', 'position', 'standard')
ORDINARY = ('all', 'uniform', 'position', 'standard')
LEARNED = ('matched', 'coherent', 'agreed_potential', 'standard')


def measured_specs(case):
    return [STRESS, ORDINARY, LEARNED] if case['target_d'] == 128 else [STRESS, LEARNED]


def scheduled(case, pilot=False, smoke=False, coverage='full'):
    specs = [STRESS] if smoke else measured_specs(case) if pilot else condition_specs(case)
    if coverage == 'balanced_long' and case['target_d'] > 16:
        # Keep every all-token/contiguous and every matched positional comparison.
        # Rotate the four extra grouping methods over the four laws, within passage.
        laws = ('mask', 'uniform', 'zipf', 'coherent')
        groups = ('word', 'syntax', 'agreed_potential', 'random_matched')
        offset = seed_for('group-rotation', case['id']) % len(laws)
        specs = [s for s in specs if s[0] != 'matched' or s[2] == 'position'
                 or s[1] == laws[(groups.index(s[2])+offset) % len(laws)]]
    return dict(case_id=case['id'], passage_id=case['passage_id'], task=case['task'],
                target_d=case['target_d'], specs=[list(s) for s in specs])


def _elapsed(value, label):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid elapsed seconds for {label}: {value!r}')
    return float(value)


def _cost_class(case, spec):
    if case['target_d'] == 128 and tuple(spec) == STRESS:
        return 'stress'
    return 'matched' if spec[0] == 'matched' else 'ordinary'


def _stress_coverage(directory, case):
    path = directory/'cases'/case['id']/'--'.join(STRESS)
    geometry = read_json(path/'condition.json')
    if geometry.get('status') != 'ok' or (geometry.get('d'), geometry.get('d_prime')) != (128,128):
        raise ValueError('The exact-128 Gemma pilot must exercise 128 actual independent token positions')
    rows = []
    for method in ('lattice','spex'):
        for r in range(1,6):
            file = path/f'{method}-{r}.json'
            if not file.exists():
                raise ValueError(f'Incomplete 128-position pilot: {file}')
            result = read_json(file)
            if result.get('method') != method or result.get('order') != r:
                raise ValueError(f'Incorrect method/order in {file}')
            physical = result.get('cost',{}).get('model_rows')
            if not isinstance(physical, int) or physical < 0:
                raise ValueError(f'Missing physical model-row count in {file}')
            status = result['status']
            if status == 'ok' and (not (path/f'{method}-{r}-pred.npz').is_file()
                                   or 'fresh' not in result.get('scores',{})):
                raise ValueError(f'Missing predictions or fidelity for completed pilot fit in {file}')
            if status not in ('ok','FitExpired','FitLimit','memory_limit','insufficient_budget_or_rank',
                              'rank_budget','numeric_limit','gpu_memory_limit','query_budget','time_budget','node_budget','deadline'):
                raise ValueError(f'Unexpected 128-position pilot status {status!r} in {file}')
            fresh_r2=result.get('scores',{}).get('fresh',{}).get('r2')
            rows.append(dict(case_id=case['id'], method=method, order=r, status=status,
                             fresh_r2_defined=isinstance(fresh_r2,(int,float)) and math.isfinite(fresh_r2),
                             effective_degree=result.get('effective_degree'), search_status=result.get('search_status'),
                             model_rows=physical, seconds=_elapsed(result['seconds'], file),
                             reason=result.get('reason')))
    return rows


def _reserve_cases(pools, tokenizers, price):
    # For exact 128 there are just three tokenizers. Find the cheapest union that
    # covers all three; taking the first exact example for each can waste hours.
    reserve = []
    for target, pool in sorted(pools.items()):
        if target != 128:
            reserve.append(min(pool,key=lambda case: price[case['id']]))
            continue
        required = frozenset(tokenizers)
        covers = {frozenset(): (0., [])}
        for case in pool:
            exact = frozenset(name for name, g in case['geometry'].items() if g['d']==128)
            for before, (cost, ids) in list(covers.items()):
                after = before | (exact & required)
                new = cost + price[case['id']]
                if after not in covers or new < covers[after][0]:
                    covers[after] = new, ids + [case]
        if required not in covers:
            raise ValueError('Missing genuine 128-position evaluation cases for one or more tokenizers')
        reserve.extend(covers[required][1])
    return reserve


def freeze(manifest, directory, calibration_seconds, target_hours=48, hard_hours=72):
    """Price complete conditions (including scoring/replay), before reading evaluation scores."""
    directory = Path(directory)
    calibration_seconds = _elapsed(calibration_seconds, 'total calibration')
    if not 0 < target_hours <= hard_hours <= 72:
        raise ValueError('Expected 0 < target hours <= hard hours <= 72')
    durations = defaultdict(list)
    natives = defaultdict(list)
    validation_seconds = 0.
    coverage = []
    for case in (c for c in manifest['cases'] if c['split']=='calibration'):
        base = directory/'cases'/case['id']
        for spec in measured_specs(case):
            f = base/'--'.join(spec)/'wall.json'
            if not f.exists():
                raise ValueError(f'Incomplete Gemma pilot: {f}')
            duration = _elapsed(read_json(f)['wall_seconds'],f)
            if duration == 0:
                raise ValueError(f'Unmeasured Gemma pilot condition: {f}')
            # The legacy lattice A/B is a one-off experiment. Its cost belongs
            # to the Gemma pilot clock, but is never repeated in production.
            legacy = sum(_elapsed(read_json(path)['action_seconds'], path)
                         for path in f.parent.glob('lattice_legacy-*.json'))
            if legacy >= duration:
                raise ValueError(f'Legacy validation accounts for the entire measured condition: {f}')
            validation_seconds += legacy
            durations[case['target_d'],_cost_class(case,spec)].append(duration - legacy)
        native = read_json(base/'native_interpreto.json')
        if native['status']!='ok':
            raise ValueError('Original Interpreto Gemma pilot failed: '+str(native.get('reason')))
        natives[case['target_d']].append(_elapsed(native.get('case_wall_seconds',native['runtime_seconds']),base))
        if case['target_d'] == 128 and case['geometry']['gemma']['d']==128:
            coverage.extend(_stress_coverage(directory,case))
    pools = defaultdict(list)
    for case in manifest['cases']:
        if case['split']=='evaluation':
            pools[case['target_d']].append(case)
    if 128 not in pools or not coverage:
        raise ValueError('Require a measured Gemma 128-position pilot and reserved 128-position evaluation cases')
    for b in pools:
        if not durations[b,'ordinary'] or not durations[b,'matched'] or not natives[b]:
            raise ValueError(f'Incomplete calibration at length {b}')
    # Unpriced loading, warmup and passage preparation time gets one additional
    # allowance for the production launch. Pilot seconds have already been spent.
    measured = sum(sum(times) for times in durations.values()) + sum(sum(times) for times in natives.values())
    overhead = max(0., calibration_seconds-measured-validation_seconds)
    rate = {key:max(times) for key,times in durations.items()}
    for b in pools:
        rate[b,'matched'] = max(rate[b,'matched'],rate[b,'ordinary'])
    scored = {method:{(row['case_id'],row['order']) for row in coverage
                      if row['method']==method and row['status']=='ok' and row['fresh_r2_defined']}
              for method in ('lattice','spex')}
    paired_orders = sorted({r for _,r in scored['lattice'] & scored['spex']})
    uncapped_spex = {(row['case_id'],row['order']) for row in coverage if row['method']=='spex'
                     and row.get('effective_degree') is not None and row['effective_degree'] >= row['order']}
    paired_uncapped = sorted({r for _,r in scored['lattice'] & scored['spex'] & uncapped_spex})
    result = dict(pilot_seconds=calibration_seconds, pilot_legacy_validation_seconds=validation_seconds,
                  study_overhead_allowance_seconds=overhead,
                  target_hours=target_hours, hard_hours=hard_hours, forecast_safety_factor=1.25,
                  measured_seconds=[dict(target_d=b,panel=p,values=vs) for (b,p),vs in durations.items()],
                  high_dimension_pilot=coverage,
                  paired_128_pilot_orders=paired_orders,
                  paired_128_uncapped_spex_orders=paired_uncapped,
                  high_dimension_advisory=('' if len(paired_uncapped)==5 else
                      'Some orders lack a paired finite fresh-donor R² with the requested SPEX degree '
                      'at 128 positions. Review completion and effective degrees in the pilot.'),
                  high_dimension_successes={m:sum(r['status']=='ok' for r in coverage if r['method']==m)
                                            for m in ('lattice','spex')})
    available = [c for pool in pools.values() for c in pool]
    candidates = []
    for tier in ('full','balanced_long'):
        jobs = {c['id']:scheduled(c,coverage=tier) for c in available}
        price = {cid:1.25*(max(natives[j['target_d']]) + sum(rate[j['target_d'],_cost_class(j,s)]
                                                              for s in j['specs'])) for cid,j in jobs.items()}
        selected = _reserve_cases(pools, manifest['tokenizer_names'],price)
        reserve_ids = {c['id'] for c in selected}
        minimum = calibration_seconds + overhead + sum(price[i] for i in reserve_ids)
        ceiling = min(hard_hours*3600,max(minimum,target_hours*3600))
        total = minimum
        extra = [[c for c in pool if c['id'] not in reserve_ids] for _,pool in sorted(pools.items())]
        for index in range(max(map(len,extra),default=0)):
            for pool in extra:
                if index<len(pool) and total+price[pool[index]['id']]<=ceiling:
                    selected.append(pool[index])
                    total += price[pool[index]['id']]
        counts = Counter(c['target_d'] for c in selected)
        candidates.append(dict(tier=tier,minimum=minimum,total=total,jobs=[jobs[c['id']] for c in selected],
                               paired_bins=sum(n>=2 for n in counts.values()), bin_counts=dict(counts)))
    result.update(minimum_total_hours=min(c['minimum'] for c in candidates)/3600,
                  candidate_forecasts=[dict(tier=c['tier'],minimum_total_hours=c['minimum']/3600,
                                            total_hours=c['total']/3600,bin_counts=c['bin_counts']) for c in candidates])
    if not any(r['model_rows'] > 0 for r in coverage):
        return result | dict(status='no_measured_128_fit',cases=[])
    allowed = [c for c in candidates if c['minimum']<=hard_hours*3600]
    if not allowed:
        return result | dict(status='minimum_exceeds_limit',cases=[])
    on_target = [c for c in allowed if c['minimum']<=target_hours*3600]
    if on_target:
        # Prefer length bins with independent passage replication. In a tie retain
        # the full donor-by-grouping factorial before adding any extra passages.
        best = max(on_target,key=lambda c:(c['paired_bins'],c['tier']=='full',len(c['jobs'])))
    else:
        best = min(allowed,key=lambda c:c['minimum'])
    return result | dict(status='ready',schedule_tier=best['tier'],passages_by_target_length=best['bin_counts'],
                         selected_minimum_total_hours=best['minimum']/3600,
                         estimated_total_hours=best['total']/3600,
                         estimated_study_hours=(best['total']-calibration_seconds)/3600,cases=best['jobs'])
