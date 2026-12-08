"""Reproduce the original game and keep independent scoring outside fit timings."""
from pathlib import Path
from time import monotonic

import numpy as np

from compare_game import DonorGame
from dataset import choice_token_ids
from fair_oracle import FairRowOracle
from model import PromptOracle
from run import read_json, save_arrays, save_json, seed_for
from scaling_data import formatted_case, make_banks, make_partition, prepare_case
from scaling_eval import bits, hybrid_audit, probes


def construct(case, job, model, adapter, legacy, out, seed, batch, guard):
    spec = job['spec']
    panel, law, grouping, density = spec
    prepared, geometry = prepare_case(case, adapter, panel)
    prior = case['geometry'][job['model']]
    if any(geometry[k] != prior[k] for k in ('d', 'L_raw')):
        raise ValueError(f'Token geometry changed for {case["id"]}')
    length = geometry['L_raw'] + int(model.bos_token_id is not None)
    choice = choice_token_ids(model.tokenizer, formatted_case(case))
    native_file = out.parent / 'native.json'
    ids = prepared.ids
    previous_native = None
    if legacy.available:
        path = legacy.directory / 'cases' / case['id'] / 'native.json'
        if path.is_file():
            previous_native = read_json(path)
    native = read_json(native_file) if native_file.exists() else previous_native
    if native and (native['input_ids'] != ids.tolist() or native['choice_ids'] != list(choice)
                   or native['gold'] != case['correct']):
        raise ValueError('Native token or answer IDs differ from the frozen source')
    top = native.get('reference_top_ids', native['top_ids']) if native else None
    oracle = PromptOracle(model, ids, choice, case['correct'],
                          targets={'top128_other','choice_probability','choice_raw_probability'},
                          frozen_top_ids=top)
    if not native_file.exists():
        save_json(native_file, dict(oracle.native, input_ids=ids, gold=case['correct'],
                                    case_id=case['id'], text=case['text'], mutable_span=case['mutable_span']))
    if not prepared.active:
        return None
    bankpath = out.parent / 'banks' / ('--'.join([panel, law, density]) + '.npz')
    if bankpath.is_file():
        with np.load(bankpath) as arrays:
            banks = dict(arrays)
    else:
        banks, audit = make_banks(prepared, adapter, law, seed_for(seed, case['id'], panel), density)
        save_arrays(bankpath, **banks)
        save_json(bankpath.with_suffix('.json'), audit)
    cfgseed = seed_for(seed, case['id'], spec) % 2**32
    meter = FairRowOracle(oracle,batch,guard=guard,
                          target='top128_other' if grouping=='adaptive_rebuild' else 'choice_probability')
    setup_path = out / 'setup.json'
    if setup_path.exists():
        setup = read_json(setup_path)
        groups = setup['groups']
    else:
        start = monotonic()
        if grouping.startswith('bounded_'):
            count = min(len(prepared.active), int(grouping.split('_')[-1]))
            groups = [part.tolist() for part in np.array_split(prepared.active, count)]
        else:
            groups, _ = make_partition(prepared, adapter, banks, grouping, meter, cfgseed, batch, guard)
        groups = [[int(p) for p in group] for group in groups]
        setup = dict(groups=groups, seconds=monotonic()-start, cost=meter.cost(length))
        save_json(setup_path, setup)
    if not groups:
        return None
    if len(groups)>job['max_features']:
        raise ValueError('Feature geometry exceeds preregistered envelope')
    restricted = adapter.sampler.restrict(prepared, banks, groups)
    recipients = np.vstack([ids[None,:], restricted['holdout']])
    # Original geomseed used tuples for groups; JSON encodes lists and tuples identically.
    geomseed = seed_for(seed,case['id'],groups) % 2**32
    masks = probes(len(groups),24,geomseed) + [(1<<len(groups))-1]
    match = legacy.match(case['id'], spec, groups=groups, banks=banks, recipients=recipients,
                         masks=masks, top_ids=oracle.top_ids,native_ids=ids,d=geometry['d'],
                         length=length, coalition_budget=1024,choice_ids=choice,gold=case['correct'])
    return dict(oracle=oracle, groups=groups, anchors=restricted['anchors'],
                fresh=restricted['audit_anchors'], recipients=recipients, masks=masks, length=length,
                setup=setup, match=match, seed=cfgseed, geomseed=geomseed, geometry=geometry)


def get_truth(data, path, batch, gold, guard):
    if path.exists():
        with np.load(path) as arrays:
            return dict(arrays), 'new_study'
    oracle, x = data['oracle'], data['recipients']
    def evaluate(target, rows):
        output = []
        for n in range(0,len(rows),batch):
            guard()
            output.append(oracle.evaluate(target,rows[n:n+batch]))
        return np.concatenate(output)
    selectors = bits(data['masks'],len(data['groups']))
    ta = DonorGame(data['anchors'],x,data['groups'],lambda rows:evaluate('top128_other',rows))(selectors)
    h, choices = hybrid_audit(data['fresh'],x,data['groups'],selectors,evaluate,batch)
    prob = evaluate('choice_probability',x)
    truth = dict(fit=ta,fresh=h.mean(axis=2,dtype=np.float64),correct=prob.argmax(-1)==gold,
                 hybrid_truth=h,hybrid_choice_raw=choices,choice=prob,recipients=x,
                 choice_raw=evaluate('choice_raw_probability',x),mask_hex=np.array([hex(m) for m in data['masks']]),
                 option_margin=np.diff(np.sort(prob,axis=-1)[:,-2:],axis=-1).ravel())
    if data['match'] is not None:
        previous = data['match'].truth
        gaps = {name:float(np.max(np.abs(truth[name]-previous[name])))
                for name in ('fit','fresh','hybrid_truth','hybrid_choice_raw','choice_raw')}
        save_json(path.with_name('archive-audit.json'), dict(maximum_absolute_differences=gaps,
                  all_selected_arrays_exact=all(delta==0 for delta in gaps.values())))
    save_arrays(path,**truth)
    return truth,'new_study'
