"""One independently charged fit, plus audits which cannot influence the search."""
import math
import resource
import sys
import time
from pathlib import Path
import numpy as np

from compare_shap import InvalidEstimate, UnidentifiableDesign
from frontier_analysis import loss
from frontier_lattice import run_lattice
from frontier_methods import fit_comparator, interpreto_sensitivities
from frontier_protocol import seed_for, SEED
from frontier_store import arrays, save
from scaling_eval import FitLimit, FitExpired


class DesignTooLarge(Exception):
    def __init__(self, total):
        self.total = total


def fit_one(game, audit, val_q, shared, job, directory, guard, key, time_left):
    d, law = game.d, game.intervention
    base = dict(case=game.case['id'], passage=game.case['passage_id'], split=game.case['split'],
                intervention=law,d=d,d_passage=game.metadata['d_passage'],
                validation_queries=val_q,
                original_correct=game.metadata['native']['constrained_correct'], **job)
    complete = audit.weights is not None
    size, b = job['anchor_n'], job['budget']
    mode = job['timing_mode']
    from scaling_condition import gpu_peak, timebox
    if mode=='cold':
        from frontier_methods import _degrees, _unanimity_weights
        game._geometry.clear()
        _degrees.cache_clear()
        _unanimity_weights.cache_clear()
    device = game.oracle.model.device
    gpu_peak(device,reset=True)
    tick = time.monotonic()
    stop_at = tick + min(time_left,20*60)
    def check():
        guard()
        if time.monotonic() >= stop_at:
            raise TimeoutError('20-minute fit limit')
    meter = game.meter(budget=b, guard=check, shared=None if mode=='cold' else shared)
    seed = seed_for(SEED,game.case['id'],law,job['seed'])
    directory = Path(directory)
    name = job['method']
    def fetch(ms):
        if b is not None and job['method']!='interpreto_sobol':
            required = game.physical_keys(ms,bank=size)
            total = meter.queries+len(required.difference(meter.table))
            if total > b:
                raise DesignTooLarge(total)
        return game.values(ms,meter,bank=size)
    def timing():
        return dict(meter.counters(),fit_seconds=time.monotonic()-tick,
                    peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
                    cuda_peak_bytes=gpu_peak(device))
    try:
        if name == 'interpreto_sobol':
            from scaling_eval import rank_evidence
            stats = interpreto_sensitivities(fetch,d,samples=16,seed=seed)
            if all(x is not None and np.isfinite(x) for x in stats['vector']['total']):
                stats['evidence'] = rank_evidence([(i,) for i in range(d)],stats['vector']['total'],
                    range(d),game.metadata['evidence_feature_indices'])
            save(directory/(key+'-sensitivity.json'),stats)
            return [dict(base, **timing(), status='ok', terms=None, attribution_only=True)]
        if name != 'lattice':
            r = job['order']
            allowance = min(1<<d,b) if b else None
            # Preflight the dense regression design before any large allocation.
            terms = sum(math.comb(d,j) for j in range(r+1))
            retries = 0
            while True:
                check()
                if allowance and name in ('kernel','svarm','faithful'):
                    if terms*allowance*8*6 > 512*1024**2:
                        if name=='faithful' and terms>allowance:
                            raise UnidentifiableDesign('fewer design points than Faithful regression terms')
                        raise MemoryError('preflight: estimated dense design above 512 MiB')
                    if name=='faithful' and terms>allowance:
                        raise UnidentifiableDesign('fewer design points than Faithful regression terms')
                try:
                    with timebox(stop_at-time.monotonic()):
                        exp = fit_comparator(name,d,r,fetch,budget=allowance,seed=seed)
                    break
                except DesignTooLarge as e:
                    # Only token identities were inspected in the rejected batch.
                    # Every already evaluated physical row stays charged.
                    retries += 1
                    allowance = min(allowance-1,max(1,int(allowance*b/e.total)))
                    if allowance < 2:
                        raise FitLimit('too few affordable coalition observations')
            pred = exp.predict(audit.masks['validation'])
            if not np.isfinite(pred).all():
                raise InvalidEstimate('nonfinite validation prediction')
            cost = timing()
            cost['fit_seconds'] -= exp.info.get('raw_tree_audit_seconds',0.)
            scored = audit.score(exp.support,exp.coefficients,exp.basis,complete=complete)
            if exp.raw_cube is not None:
                scored['raw_tree_local_r2'] = loss(audit.y['local'],exp.raw_predict(audit.masks['local']),audit.weights)['r2']
            arrays(directory/(key+'.npz'),dict(support=exp.support,coefficients=exp.coefficients,
                                              **({'raw_tree_cube':exp.raw_cube} if exp.raw_cube is not None else {})))
            save(directory/(key+'-solver.json'),exp.info)
            attempted = (None if name=='proxyshap' else
                         (1<<d)-1 if exp.info.get('solver_input')=='complete' else terms-1)
            return [dict(base,**cost,**scored,status='ok',basis=exp.basis,attempted_terms=attempted,
                         possible_terms=terms-1, full_data_surrogate=name=='proxyshap' and b is None,
                         raw_tree_audit_seconds=exp.info.get('raw_tree_audit_seconds'),
                         coalition_allowance=allowance,design_retries=retries)]
        setup_seconds = time.monotonic()-tick
        info = run_lattice(game.anchors[:size],game.recipient,game.groups,meter.evaluate,
                           mode='deletion' if law=='deletion' else 'swap',
                           baseline=game.baseline,epsilon=.01,reference_cutoff=job['variant']=='reference_cutoff',
                           counters=meter.counters,batch_size=game.batch_size,deadline=stop_at)
        # Each natural-stop or intermediate row only sees the prefix that it paid for.
        co = info.pop('coefficients')
        support = np.array(info['support'],dtype=int)
        arrays(directory/(key+'.npz'),dict(support=support,coefficients=co))
        save(directory/(key+'-search.json'),info)
        final_cost = timing()
        stops = info['threshold_stops']
        blocks = info['paid_blocks']
        def row(event, variant, *, order=None):
            n = event.get('paid_count',len(support))
            s, c = support[:n], co[:n]
            actual_order = max((i.bit_count() for i in s),default=0)
            if order is not None:
                keep = np.array([i.bit_count()<=order for i in s])
                s,c=s[keep],c[keep]
            native = event['anchor_mse']/event['anchor_variance'] if event['anchor_variance'] else None
            cost = dict(event.get('cost',final_cost))
            cost.pop('fit_seconds', None)
            elapsed = setup_seconds + event.get('elapsed_seconds',info['fit_seconds'])
            if len(s):
                from frontier_lattice import predict_lattice
                started = time.monotonic()
                predict_lattice(s,c,audit.masks['validation'])
                elapsed += time.monotonic()-started
            result = dict(base,**cost,status='ok',search_status=info['status'],native_variance_defined=bool(info['anchor_variance']),
                          fit_seconds=elapsed,order=actual_order if order is None else order,
                          variant=variant,sequence_max_order=actual_order,
                          basis='subset',native_loss=native,native_numerator=event['anchor_mse']*size,
                          native_denominator=event['anchor_variance']*size,
                          attempted_terms=event['computed_nodes']-1)
            if order is not None:
                result['full_search_native_loss']=result.pop('native_loss')
                result.pop('native_numerator')
                result.pop('native_denominator')
            if not len(s):
                return dict(result,status='no_paid_predictor',terms=0)
            return dict(result,**audit.score(s,c,'subset',complete=complete,extra=variant!='paid_path'))
        main = stops.get(.05)
        # On budget exhaustion, the last acquired dictionary is usable. Charge even
        # the later unsuccessful expansions to this capped run.
        last = dict(paid_count=len(support),anchor_mse=info['anchor_mse'],anchor_variance=info['anchor_variance'],
                    computed_nodes=info['computed_nodes'],cost=final_cost,elapsed_seconds=info['fit_seconds'])
        choice = main if main is not None else last
        if not len(support):
            return [dict(base,**final_cost,status=info['status'],terms=0)]
        result = [row(choice, job['variant'])]
        result[0]['main_epsilon_reached'] = main is not None if info['anchor_variance'] else None
        result[0]['search_status'] = 'epsilon' if main is not None else info['status']
        if b is None and job['variant']=='primary':
            for tol in (.10,.01):
                if tol in stops:
                    result.append(row(stops[tol],'epsilon_'+str(tol)))
            for r in range(1,min(d,10)+1):
                result.append(row(choice,'order_slice',order=r))
            # Show only distinct paths at predeclared physical allowances.
            events = {}
            for allowance in (16,32,64,128,256,512,1024,2048,4096):
                paid = [e for e in blocks if e['cost']['queries']<=allowance]
                if paid:
                    events[paid[-1]['paid_count']] = paid[-1]
            for event in events.values():
                result.append(row(event,'paid_path'))
        return result
    except (FitLimit,FitExpired,UnidentifiableDesign,InvalidEstimate,TimeoutError,MemoryError) as exc:
        if isinstance(exc,FitExpired) and name=='proxyshap':
            from frontier_proxy import reset_worker
            reset_worker()
        # Distinguish documented method/coverage limits from genuine programming bugs.
        return [dict(base,**timing(),status=type(exc).__name__,reason=str(exc))]
