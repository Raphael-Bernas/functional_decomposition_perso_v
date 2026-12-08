"""One condition. Search, full-game baselines and auxiliary measures have separate clocks."""
from fair_design import economic_budget
from time import monotonic

import numpy as np

from compare_shap import InvalidEstimate, UnidentifiableDesign
from compare_sobol import sobol_coefficients, sobol_indices, sobol_predict
from fair_lattice import fit_lattice, readouts
from fair_oracle import FairDonorGame, FairRowOracle
from run import read_json, save_arrays, save_json
from scaling_eval import bits, evaluate_prediction, hybrid_scores
from scaling_methods import fit


def assess(truth, predicted):
    return evaluate_prediction(truth['fit'],truth['fresh'],predicted,truth['correct'])


def meter_game(data,batch,guard):
    meter = FairRowOracle(data['oracle'],batch,guard=guard,fixed_batch=True)
    return meter,FairDonorGame(data['anchors'],data['recipients'],data['groups'],meter)


def lattice_part(data,truth,out,batch,guard,deadline,*,reference_cutoff=True):
    path = out/'lattice.json'
    if path.exists() and read_json(path)['status'] != 'deadline':
        return
    meter = FairRowOracle(data['oracle'],batch,guard=guard,fixed_batch=True)
    cost = lambda:meter.cost(data['length'])
    masks = data['masks']
    d = len(data['groups'])
    # Atomically publish blocks. An abruptly killed process leaves previously paid coefficients.
    blocks = out/'paid'
    blocks.mkdir(exist_ok=True)
    # A resumed search starts one fresh attempt. Never mix prefixes from different attempts.
    attempt = 1+max([int(p.name) for p in blocks.iterdir() if p.name.isdigit()] or [0])
    directory = blocks/str(attempt)
    def checkpoint(support,values,event):
        save_arrays(directory/f"{event['paid_count']:05d}.npz",support=np.array(support),
                    coefficients=values,seconds=event['elapsed_seconds'],
                    unique_inputs=event['cost']['unique_inputs'],model_rows=event['cost']['model_rows'])
    predicted,info = fit_lattice(data['anchors'],data['recipients'],data['groups'],meter,masks,
                                 batch_size=batch,deadline=deadline,counters=cost,on_checkpoint=checkpoint,
                                 include_coefficients=True,return_predictions=False,epsilon=.05,reference_cutoff=reference_cutoff)
    coefficients=info.pop('coefficients',None)
    info.update(attempt=attempt,cost=cost(), scores_by_order={}, snapshots=[])
    if coefficients is None:
        save_json(path,info)
        return
    support=info['support']
    # Post-hoc fits at degrees above the retained order plateau by construction.
    start=monotonic()
    curves=readouts(support,coefficients,masks,d,orders=range(1,d+1))
    info['readout_seconds']=monotonic()-start
    timings=curves['timings']
    info['readout_timing']=timings
    info['all_orders_seconds']=info['total_seconds']+timings['canonical_cumulative_seconds'][d]
    info['projected_all_orders_seconds']=(info['total_seconds']+timings['walsh_transform_seconds']
                                          +timings['projected_cumulative_seconds'][d])
    info['ksii_all_orders_seconds']=(info['total_seconds']+timings['sii_transform_seconds']
                                     +timings['ksii_cumulative_seconds'][d])
    save_arrays(out/'lattice-coefficients.npz', support=support, coefficients=coefficients,
                canonical=np.stack(list(curves['canonical'].values())),
                projected=np.stack(list(curves['projected'].values())),
                ksii=np.stack(list(curves['ksii'].values())),
                first=curves['sobol_first'],total=curves['sobol_total'],
                selector_variance=curves['selector_variance'])
    for order in range(1,d+1):
        info['scores_by_order'][order]={k:assess(truth,curves[k][order]) for k in ('canonical','projected','ksii')}
    p=curves['canonical'][d]
    info['hybrid_correctness']=hybrid_scores(truth['hybrid_truth'],truth['hybrid_choice_raw'],p,data['gold'])
    # Score the actual paid predictor when each degree first becomes available and at geometric
    # term counts. These held-out scores cannot affect the search or its stopping test.
    cardinalities=np.array([s.bit_count() for s in support])
    last=0
    prev_order=-1
    for event in info['paid_blocks']:
        count=event['paid_count']
        highest=int(cardinalities[:count].max())
        if highest>prev_order or count>=max(2,2*last) or count==len(support):
            decode_start=monotonic()
            included=np.array([[(m&s)==s for s in support[:count]] for m in masks],dtype=float)
            decoded=(included@coefficients[:count].reshape(count,-1)).reshape(p.shape)
            info['snapshots'].append(dict(event,degree=highest,decode_seconds=monotonic()-decode_start,
                fresh=assess(truth,decoded)['fresh']))
            last=count
            prev_order=highest
    save_json(path,info)


def cube_part(data,out,batch,guard):
    path = out/'fit-cube.npz'
    if path.exists():
        with np.load(path) as a:
            return a['table'],float(a['seconds']),int(a['rows'])
    meter,game=meter_game(data,batch,guard)
    d=len(data['groups'])
    start=monotonic()
    table=game(bits(list(range(1<<d)),d))
    elapsed=monotonic()-start
    cost=meter.cost(data['length'])
    save_arrays(path,table=table,seconds=elapsed,rows=cost['model_rows'])
    save_json(out/'cube-cost.json',cost)
    return table,elapsed,cost['model_rows']


def grid_part(data,truth,out,batch,guard):
    from fair_kernel import kernel_orders
    if (out/'kernel-full.json').is_file() and (out/'sobol.json').is_file():
        return
    table,table_seconds,model_rows=cube_part(data,out,batch,guard)
    masks,d=data['masks'],len(data['groups'])
    cost=dict(table_seconds=table_seconds,model_rows=model_rows)
    if not (out/'sobol.json').is_file():
        begin=monotonic()
        w=sobol_coefficients(table)
        transform=monotonic()-begin
        predictions={}
        times={}
        for r in range(1,d+1):
            tick=monotonic()
            predictions[r]=sobol_predict(w,np.array(masks),r)
            times[r]=monotonic()-tick
        start=monotonic()
        sensitivities=[sobol_indices(w[:,i]) for i in range(w.shape[1])]
        sensitivity_seconds=monotonic()-start
        save_arrays(out/'sobol-arrays.npz',first=[s['first'] for s in sensitivities],
                    total=[s['total'] for s in sensitivities],order_energy=[s['order'] for s in sensitivities],
                    prediction=np.stack(list(predictions.values())))
        by={r:dict(seconds=table_seconds+transform+times[r],scores=assess(truth,p))
            for r,p in predictions.items()}
        save_json(out/'sobol.json',dict(cost,by_order=by,status='ok',sensitivity_seconds=sensitivity_seconds,
                  all_orders_seconds=table_seconds+transform+sum(times.values())))
    if not (out/'kernel-full.json').is_file():
        guard()
        result=kernel_orders(table,masks,data['seed'],strict=False)
        by={}
        saved={}
        for r,row in result['by_order'].items():
            shared=row.pop('prediction')
            standalone=row.pop('standalone_prediction')
            saved[f'standalone_{r}']=standalone
            saved[f'shared_{r}']=shared
            by[r]=dict(row,seconds=table_seconds+row['standalone_seconds'],
                       scores=assess(truth,standalone),shared_scores=assess(truth,shared) if row['shared_verified'] else {})
        save_arrays(out/'kernel-full-predictions.npz',**saved)
        save_json(out/'kernel-full.json',dict(cost,status='ok',by_order=by,
                  all_orders_seconds=table_seconds+result['shared_seconds'],backend=result['backend']))


def economy_part(data,truth,out,batch,guard):
    from fair_kernel import sampled_kernel
    d=len(data['groups'])
    for r in range(1,d+1):
        path=out/f'kernel-economic-{r}.json'
        if path.exists():
            continue
        allowance=economic_budget(d,r)
        if allowance==1<<d:
            save_json(path,dict(status='same_as_full',budget=allowance))
            continue
        guard()
        meter,game=meter_game(data,batch,guard)
        start=monotonic()
        try:
            p,info=sampled_kernel(game,d,r,data['masks'],data['seed'],allowance)
            seconds=monotonic()-start
            result=dict(status='ok',scores=assess(truth,p),backend=info['backend'])
            save_arrays(path.with_suffix('.npz'),prediction=p)
        except (UnidentifiableDesign,InvalidEstimate,np.linalg.LinAlgError) as exc:
            seconds=monotonic()-start
            result=dict(status='unidentifiable',reason=str(exc))
        save_json(path,dict(result,order=r,budget=allowance,seconds=seconds,cost=meter.cost(data['length'])))


def economical_all_orders(data,truth,out,batch,guard):
    from fair_kernel import progressive_sampled_kernel
    path=out/'kernel-economic-shared.json'
    if path.exists():
        return
    d=len(data['groups'])
    budget=economic_budget(d,d)
    if budget==1<<d:
        save_json(path,dict(status='same_as_full',budget=budget))
        return
    meter,game=meter_game(data,batch,guard)
    start=monotonic()
    try:
        result=progressive_sampled_kernel(game,d,data['masks'],data['seed'],budget)
        predictions=result.pop('by_order')
        save_arrays(path.with_suffix('.npz'),**{f'order_{r}':row['prediction'] for r,row in predictions.items()})
        by={r:dict(seconds=row['shared_prefix_seconds'],scores=assess(truth,row['prediction']))
            for r,row in predictions.items()}
        record=dict(result,status='ok',by_order=by,all_orders_seconds=result['shared_seconds'])
    except (UnidentifiableDesign,InvalidEstimate,np.linalg.LinAlgError) as exc:
        status='numeric_limit' if isinstance(exc,InvalidEstimate) else 'unidentifiable'
        record=dict(status=status,reason=str(exc),seconds=monotonic()-start)
    save_json(path,dict(record,budget=budget,cost=meter.cost(data['length'])))


def additional(data,truth,out,batch,guard,do_spex):
    from fair_reuse import PREDICTORS
    matched=data['match']
    d=len(data['groups'])
    # Secondary families are already covered in the earlier scaling comparison.
    # Import verified records. Only the preregistered SPEX panel needs missing fits.
    if not (out/'legacy.json').exists():
        records=[]
        if matched:
            for name in sorted(PREDICTORS|{'interpreto_matched'}):
                for r in ([0] if name=='interpreto_matched' else range(1,min(5,d)+1)):
                    rec=matched.record(name,r)
                    if rec:
                        records.append({k:rec[k] for k in ('method','order','source','historical_seconds',
                            'timing_comparable','scores','first','total','effective_degree') if k in rec})
        save_json(out/'legacy.json',records)
    if do_spex:
        for r in range(1,min(5,d)+1):
            path=out/f'spex-{r}.json'
            if path.exists():
                continue
            guard()
            meter,game=meter_game(data,batch,guard)
            begin=monotonic()
            p,info=fit('spex',r,d,game,None,data['masks'],seed=data['seed'],budget=1024,
                       output_shape=(len(data['recipients']),129),check=guard)
            elapsed=monotonic()-begin
            if p is not None:
                info['scores']=assess(truth,p)
                save_arrays(path.with_suffix('.npz'),prediction=p)
            save_json(path,dict(info,seconds=elapsed,cost=meter.cost(data['length'])))
