"""One independently checkpointed scaling condition with matched probes and backgrounds."""
import gc
import signal
from contextlib import contextmanager
from time import monotonic

import numpy as np

from compare_game import DonorGame
from lattice import run_search
from run import read_json, save_arrays, save_json, seed_for
from scaling_eval import (FitExpired, FitLimit, RowOracle, audit_explanation, audit_span, bits, evaluate_prediction,
                          hybrid_audit, hybrid_scores, matched_sobol, probes, rank_evidence, score_rows)


@contextmanager
def timebox(seconds):
    def expired(signum, frame):
        raise FitExpired('per-fit wall-clock limit')
    prev = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


def gpu_peak(device, reset=False):
    if device != 'cuda':
        return None
    import torch
    torch.cuda.synchronize()
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated()


def run_condition(directory, case, prepared, geometry, adapter, oracle, banks, spec, cfg, wheel, on_fit=None):
    import torch
    from scaling_data import make_partition
    from scaling_methods import METHODS, fit
    directory.mkdir(parents=True, exist_ok=True)
    panel, law, grouping, density = spec
    extended=(case['target_d']==128 and (panel,law,grouping,density)==('all','mask','position','standard'))
    if extended and 'large_stress' in cfg:
        cfg=cfg | cfg['large_stress']
    seed = seed_for(cfg['seed'],case['id'],spec) % 2**32
    batch, length, gold = cfg['batch'], geometry['L'], case['correct']
    native = prepared.ids
    setupfile = directory/'condition.json'
    if setupfile.exists():
        setup = read_json(setupfile)
    else:
        target = 'top128_other' if grouping == 'adaptive_rebuild' else 'choice_probability'
        meter = RowOracle(oracle, batch, cfg['rows'], target=target)
        start = monotonic()
        try:
            with timebox(cfg['fit_seconds']):
                groups, _ = make_partition(prepared,adapter,banks,grouping,meter,seed,batch)
            state = 'ok' if groups else 'no_groups'
        except (FitExpired, FitLimit) as exc:
            groups, state = (), type(exc).__name__
        except torch.OutOfMemoryError as exc:
            groups, state = (), 'gpu_memory_limit'
            if oracle.model.device=='cuda':
                torch.cuda.empty_cache()
        setup = dict(case_id=case['id'],passage_id=case['passage_id'],task=case['task'], model=cfg['model'],
                     panel=panel,law=law,grouping=grouping,density=density,d=geometry['d'],
                     d_prime=len(groups),L=length,groups=groups,setup_seconds=monotonic()-start,
                     setup_cost=meter.cost(length),extended_stress=extended, row_budget=cfg['rows'],
                     coalition_budget=cfg['coalitions'], fit_limit_seconds=cfg['fit_seconds'], status=state, native_correct=oracle.native['constrained_correct'])
        save_json(setupfile,setup)
    groups = setup['groups']
    methods = tuple(cfg.get('methods', METHODS))
    d = len(groups)
    orders = [r for r in cfg.get('orders',range(1,6)) if r<=d]
    actions = [(name, r) for name in methods for r in orders] + [('interpreto_matched',0)]
    if cfg.get('legacy') and grouping=='position':
        actions += [('lattice_legacy',r) for r in orders if r in (1,max(orders))]
    if not d:
        return
    if all((directory/f'{m}-{r}.json').exists() for m,r in actions):
        return
    restricted = adapter.sampler.restrict(prepared,banks,groups)
    anchors, fresh = restricted['anchors'], restricted['audit_anchors']
    recipients = np.vstack([native[None,:], restricted['holdout']])
    geomseed = seed_for(cfg['seed'],case['id'],groups) % 2**32
    masklist = probes(d,cfg['probes'],geomseed) + [(1<<d)-1]
    truth_path = directory/'truth.npz'
    if not truth_path.exists():
        truth_begin=monotonic()
        def independent(target):
            def evaluate(rows):
                return np.concatenate([oracle.evaluate(target,rows[i:i+batch]) for i in range(0,len(rows),batch)])
            return evaluate
        selector = bits(masklist,d)
        score_fn = independent('top128_other')
        ta = DonorGame(anchors,recipients,groups,score_fn)(selector)
        individual,hybrid_choices=hybrid_audit(fresh,recipients,groups,selector,oracle.evaluate,batch)
        tb=individual.mean(axis=2,dtype=np.float64)
        choice = independent('choice_probability')(recipients)
        raw = independent('choice_raw_probability')(recipients)
        sort = np.sort(choice,axis=-1)
        save_arrays(truth_path, fit=ta, fresh=tb, correct=choice.argmax(-1)==gold,
                    hybrid_truth=individual, hybrid_choice_raw=hybrid_choices, choice=choice, choice_raw=raw, option_margin=sort[:,-1]-sort[:,-2], recipients=recipients,
                    mask_hex=np.array([hex(m) for m in masklist]),audit_seconds=monotonic()-truth_begin)
    with np.load(truth_path) as f:
        ta, tb, correct = f['fit'], f['fresh'], f['correct']
        individual,hybrid_choices=f['hybrid_truth'],f['hybrid_choice_raw']
    order_rng = np.random.default_rng(seed)
    order_rng.shuffle(actions)
    finished=sum((directory/f'{m}-{k}.json').exists() for m,k in actions)
    for name,r in actions:
        path = directory/f'{name}-{r}.json'
        if path.exists():
            continue
        if on_fit:
            on_fit(name,r,finished,len(actions))
        action_start=monotonic()
        oracle.cache.clear()
        meter = RowOracle(oracle,batch,cfg['rows'])
        device = oracle.model.device
        def perform(ev):
            game = DonorGame(anchors,recipients,groups,ev)
            if name=='interpreto_matched':
                return None, matched_sobol(game,d,cfg['sobol_samples'],geomseed,wheel)
            def search(k):
                return run_search(anchors, groups, ev, epsilon=.05, reference_cutoff=True,
                                  max_order=k,max_nodes=None,batch_size=batch,
                                  batch_siblings=name!='lattice_legacy',support_only=True)
            return fit('lattice' if name=='lattice_legacy' else name,r,d,game,search,masklist,
                       seed=seed, budget=cfg['coalitions'],output_shape=(len(recipients),129))
        baseline_memory=gpu_peak(device,reset=True)
        start = monotonic()
        try:
            with timebox(cfg['fit_seconds']):
                prediction, row = perform(meter)
        except (FitExpired,FitLimit) as exc:
            prediction, row = None, dict(status=type(exc).__name__,reason=str(exc))
        except torch.OutOfMemoryError as exc:
            prediction, row = None, dict(status='gpu_memory_limit',reason=str(exc))
            if device=='cuda':
                torch.cuda.empty_cache()
        peak = gpu_peak(device)
        row.update(method=name,order=r, seconds=monotonic()-start, peak_gpu_bytes=peak, peak_extra_gpu_bytes=(peak-baseline_memory if peak is not None else None),
                   cost=meter.cost(length), seed=seed)
        if row['status']=='ok':
            if prediction is not None:
                if prediction.shape != tb.shape or not np.isfinite(prediction).all():
                    raise ValueError(f'Invalid reconstructed shape or values from {name}')
                row['scores'] = evaluate_prediction(ta,tb,prediction,correct)
                row['hybrid_correctness']=hybrid_scores(individual,hybrid_choices,prediction,gold)
                row['donor_reference'] = score_rows(tb[:-1,1:],ta[:-1,1:])
                save_arrays(directory/f'{name}-{r}-pred.npz', prediction=prediction)
            if cfg['replay']:
                replay = RowOracle(oracle,batch,cfg['rows'],replay=meter.table)
                try:
                    with timebox(cfg['fit_seconds']):
                        start = monotonic()
                        pred2, info2 = perform(replay)
                        elapsed = monotonic()-start
                    if (info2['status']!='ok' or replay.table.keys()!=meter.table.keys()
                            or (prediction is not None and not np.allclose(prediction,pred2,atol=1e-8,rtol=1e-6))
                            or not np.allclose(row.get('group_scores',[]),info2.get('group_scores',[]),atol=1e-8)):
                        raise ValueError('Oracle replay disagrees with live fit')
                    row['replay_seconds'] = elapsed
                    row['replay_status'] = 'ok'
                except FitExpired:
                    row['replay_status']='timed_out'
            group_scores = row.get('group_scores',[])
            if len(group_scores)==d:
                row['evidence'] = rank_evidence(groups,group_scores,geometry['passage_positions'],
                                                geometry['evidence_positions'])
                del_meter=RowOracle(oracle,batch,cfg['rows'])
                row['removal'] = audit_explanation(DonorGame(fresh,recipients[:1],groups,del_meter),
                                                   groups,group_scores,geomseed)
                row['span_removal'] = audit_span(DonorGame(fresh,recipients[:1],groups,del_meter),
                                                 groups,group_scores,geomseed)
                if name=='interpreto_matched':
                    row['first_span_removal']=audit_span(DonorGame(fresh,recipients[:1],groups,del_meter),
                                                         groups,row['first'],geomseed)
                row['audit_cost']=del_meter.cost(length)
        row['action_seconds']=monotonic()-action_start
        save_json(path,row)
        finished+=1
        del meter
        gc.collect()
