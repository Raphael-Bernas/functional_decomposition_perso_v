"""Paired, passage-weighted comparisons of a full lattice to fixed-order predictors."""
import csv
import fcntl
import json
from pathlib import Path
from collections import defaultdict

import numpy as np


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def score_fields(scores):
    r=scores.get('fresh',{})
    return dict(r2=r.get('r2'),tv=r.get('total_variation'),rmse=r.get('rmse'),
                agreement=r.get('winner_agreement'),fit_r2=scores.get('fit',{}).get('r2'),
                endpoint_r2=scores.get('endpoint',{}).get('r2'))


def collect(out):
    rows,events,status,sensitivity,all_orders=[],[],[],[],[]
    for folder in sorted((out/'cases').glob('*/*')):
        if not (folder/'condition.json').is_file():
            if (folder/'done.json').is_file():
                status.append(load(folder/'done.json'))
            continue
        meta=load(folder/'condition.json')
        key=dict(case=meta['case'],passage=meta['passage_id'],condition='--'.join(meta['spec']),
                 d=meta['d'],d_prime=meta['d_prime'],native_correct=meta['native_correct'])
        setup=meta['grouping_seconds']
        def row(method,order,scores,seconds,model_rows,**extra):
            rows.append(dict(key,method=method,order=int(order),**score_fields(scores),
                             seconds=seconds,total_seconds=seconds+setup if seconds is not None else None,
                             model_rows=model_rows,**extra))
        lat=load(folder/'lattice.json') if (folder/'lattice.json').exists() else {}
        status.append(dict(key,study_complete=(folder/'done.json').exists(),lattice_status=lat.get('status','pending'),
                           epsilon_reached=lat.get('converged'),reached_order=lat.get('max_order'),
                           terms=lat.get('paid_terms'),anchor_mse=lat.get('anchor_mse'),
                           anchor_variance=lat.get('anchor_variance')))
        retry=folder/'ungated'/'lattice.json'
        if retry.is_file():
            retry_meta=load(retry)
            status[-1].update(ungated_status=retry_meta['status'],ungated_max_order=retry_meta['max_order'],
                              ungated_seconds=retry_meta['total_seconds'],ungated_anchor_mse=retry_meta['anchor_mse'])
            for r,results in retry_meta['scores_by_order'].items():
                row('lattice_ungated_sensitivity',r,results['canonical'],retry_meta['all_orders_seconds'],
                    retry_meta['cost']['model_rows'],search_status=retry_meta['status'])
        if lat.get('scores_by_order'):
            timing=lat['readout_timing']
            for r,results in lat['scores_by_order'].items():
                for label in results:
                    time=lat['total_seconds']+timing[label+'_cumulative_seconds'][r]
                    if label=='projected':
                        time+=timing['walsh_transform_seconds']
                    elif label=='ksii':
                        time+=timing['sii_transform_seconds']
                    row('lattice_'+label,r,results[label],time,lat['cost']['model_rows'],
                        search_status=lat['status'],reached_order=lat['max_order'],
                        above_reached_order=int(r)>lat['max_order'],
                        seconds_with_checkpoint_io=time+lat.get('checkpoint_io_seconds',0.))
            all_orders.extend(dict(key,method='lattice_'+family,seconds=lat[keyname],status=lat['status'])
                              for family,keyname in [('canonical','all_orders_seconds'),('projected','projected_all_orders_seconds'),('ksii','ksii_all_orders_seconds')] if keyname in lat)
            for point in lat['snapshots']:
                events.append(dict(key,terms=point['paid_count']-1,order=point['degree'],
                    seconds=point['elapsed_seconds']+point.get('decode_seconds',0.),
                    paid_seconds=point['elapsed_seconds'],decode_seconds=point.get('decode_seconds'),unique_inputs=point['cost']['unique_inputs'],
                    model_rows=point['cost']['model_rows'],r2=point['fresh'].get('r2')))
        for name,method in [('kernel-full','kernel_full_standalone'),('sobol','sobol_exact')]:
            path=folder/(name+'.json')
            if not path.exists():
                continue
            record=load(path)
            joint_status = ('numeric_limit' if any(not item.get('shared_verified',True)
                           for item in record['by_order'].values()) else record['status'])
            all_orders.append(dict(key,method='kernel_full_shared' if name=='kernel-full' else method,
                                   seconds=record['all_orders_seconds'],status=joint_status))
            for r,value in record['by_order'].items():
                row(method,r,value['scores'],value['seconds'],record['model_rows'])
                if name=='kernel-full':
                    row('kernel_full_shared',r,value['shared_scores'],
                        record['table_seconds']+value['shared_prefix_seconds'],record['model_rows'],
                        fit_status='ok' if value.get('shared_verified',True) else 'numeric_limit')
        p_shared=folder/'kernel-economic-shared.json'
        if p_shared.is_file():
            shared=load(p_shared)
            if shared['status']=='ok':
                all_orders.append(dict(key,method='kernel_sampled_shared',seconds=shared['all_orders_seconds'],status='ok'))
                for r,item in shared['by_order'].items():
                    row('kernel_sampled_shared',r,item['scores'],item['seconds'],shared['cost']['model_rows'])
            elif shared['status']=='same_as_full':
                full_path=folder/'kernel-full.json'
                if full_path.exists():
                    full=load(full_path)
                    verified=all(v.get('shared_verified',True) for v in full['by_order'].values())
                    all_orders.append(dict(key,method='kernel_sampled_shared',seconds=full['all_orders_seconds'],status='same_as_full' if verified else 'numeric_limit'))
                    for r,item in full['by_order'].items():
                        row('kernel_sampled_shared',r,item['shared_scores'],full['table_seconds']+item['shared_prefix_seconds'],
                            full['model_rows'],fit_status='same_as_full' if item.get('shared_verified',True) else 'numeric_limit')
            else:
                for r in range(1,key['d_prime']+1):
                    row('kernel_sampled_shared',r,{},None,shared['cost']['model_rows'],fit_status=shared['status'],reason=shared.get('reason'))
        for path in sorted(folder.glob('kernel-economic-[0-9]*.json')):
            result=load(path)
            r=int(path.stem.split('-')[-1])
            if result['status']=='same_as_full':
                if (folder/'kernel-full.json').is_file():
                    full=load(folder/'kernel-full.json')
                    item=full['by_order'][str(r)]
                    row('kernel_sampled',r,item['scores'],item['seconds'],full['model_rows'],fit_status='same_as_full',budget=result['budget'])
            else:
                row('kernel_sampled',r,result.get('scores',{}),result['seconds'],result['cost']['model_rows'],
                    fit_status=result['status'],budget=result['budget'],reason=result.get('reason'))
        for path in sorted(folder.glob('spex-*.json')):
            rec=load(path)
            row('spex',int(path.stem.split('-')[-1]),rec.get('scores',{}),rec['seconds'],
                rec['cost']['model_rows'],fit_status=rec['status'],effective_degree=rec.get('effective_degree'),reason=rec.get('reason'))
        if (folder/'legacy.json').exists():
            for rec in load(folder/'legacy.json'):
                if rec.get('scores'):
                    row(rec['method']+'_historical',rec['order'],rec['scores'],None,None,
                        historical_seconds=rec['historical_seconds'])
        exact,estimated=folder/'sobol-arrays.npz',folder/'lattice-coefficients.npz'
        if exact.exists() and estimated.exists():
            with np.load(exact) as a, np.load(estimated) as b:
                for kind in ('first','total'):
                    for i,(ref,pred) in enumerate(zip(a[kind],b[kind],strict=True)):
                        if np.isfinite(ref).all() and np.isfinite(pred).all():
                            sensitivity.append(dict(key,kind=kind,recipient=i,mean_abs_error=float(abs(pred-ref).mean()),
                                 largest_group_agrees=int(np.argmax(ref)==np.argmax(pred))))
    return rows,events,status,sensitivity,all_orders


def paired(rows):
    eligible=defaultdict(dict)
    for row in rows:
        eligible[(row['case'],row['condition'],row['order'])][row['method']]=row
    output=[]
    for group in eligible.values():
        for family in ('canonical','projected','ksii'):
            lattice=group.get('lattice_'+family)
            if lattice is None or lattice.get('search_status')!='epsilon' or lattice['r2'] is None:
                continue
            for key in ('kernel_full_standalone','kernel_full_shared','kernel_sampled','kernel_sampled_shared','sobol_exact','spex'):
                base=group.get(key)
                if base is None or base['r2'] is None or not base['seconds']:
                    continue
                ratio=lattice['seconds']/base['seconds']
                gap=lattice['r2']-base['r2']
                output.append(dict(case=lattice['case'],passage=lattice['passage'],condition=lattice['condition'],
                    d_prime=lattice['d_prime'],order=lattice['order'],reached=lattice['reached_order'],
                    above_reached=lattice['above_reached_order'],lattice=family,comparator=key,
                    time_ratio=ratio,total_time_ratio=lattice['total_seconds']/base['total_seconds'],r2_delta=gap,tv_delta=lattice['tv']-base['tv'],
                    faster=ratio<1,faster_within_002=ratio<1 and gap>=-.02))
    return output


def summarize(pairs):
    groups=defaultdict(list)
    for p in pairs:
        groups[(p['lattice'],p['comparator'],p['order'])].append(p)
    summary=[]
    for (family,comp,order),entries in sorted(groups.items()):
        per=defaultdict(list)
        for entry in entries:
            per[entry['passage']].append([entry['time_ratio'],entry['r2_delta'],
                                          entry['faster'],entry['faster_within_002']])
        values=np.array([np.mean(a,axis=0) for a in per.values()])
        # One vote per passage. All orders/conditions on a passage stay together.
        rng=np.random.default_rng(7633)
        samples=values[rng.integers(len(values),size=(2000,len(values)))].mean(axis=1)
        means=values.mean(axis=0)
        record=dict(lattice=family,comparator=comp,order=order,n_passages=len(values),n_pairs=len(entries))
        for index,name in enumerate(('mean_time_ratio','mean_r2_delta','fraction_faster','fraction_faster_within_002')):
            record[name]=means[index]
            record[name+'_lo'],record[name+'_hi']=(np.quantile(samples[:,index],[.025,.975]) if len(per)>1 else (None,None))
        summary.append(record)
    return summary


def recover_incomplete(out):
    """Report durable paid prefixes after a hard interruption, even without a fit JSON."""
    from scaling_eval import score_rows
    recovered=[]
    for path in sorted((out/'cases').glob('*/*/condition.json')):
        folder=path.parent
        if (folder/'lattice.json').exists() or not (folder/'truth.npz').exists():
            continue
        meta=load(path)
        key=dict(case=meta['case'],passage=meta['passage_id'],condition='--'.join(meta['spec']))
        attempts=folder/'paid'
        if not attempts.is_dir():
            continue
        candidates=[]
        for attempt in attempts.iterdir():
            files=sorted(attempt.glob('*.npz'))
            if files:
                candidates.append((int(files[-1].stem),int(attempt.name),files))
        if not candidates:
            continue
        _,attempt,files=max(candidates)
        selected=[]
        coefficients=[]
        for file in files:
            with np.load(file) as delta:
                selected.extend(map(int,delta['support']))
                coefficients.extend(delta['coefficients'])
                elapsed=float(delta['seconds'])
                rows=int(delta['model_rows'])
            if len(selected)!=int(file.stem) or len(set(selected))!=len(selected):
                raise ValueError(f'Incomplete journal sequence in {folder}')
        masks=[int(m,16) for m in meta['mask_hex'][:-1]]
        values=np.stack(coefficients)
        weights=np.asarray([[(s&m)==s for s in selected] for m in masks],dtype=float).reshape(len(masks),len(selected))
        pred=(weights@values.reshape(len(selected),-1)).reshape((len(masks),)+values.shape[1:])
        with np.load(folder/'truth.npz') as data:
            metrics=score_rows(data['fresh'][:-1,1:],pred[:,1:])
        recovered.append(dict(key,status='interrupted_partial',attempt=attempt,paid_terms=len(selected)-1,
            order=max(s.bit_count() for s in selected),seconds=elapsed,model_rows=rows,**metrics))
    return recovered


def matched_thresholds(rows,events):
    targets=(.5,.8,.9,.95)
    curves=defaultdict(list)
    for row in rows:
        if row['method'].endswith('_historical'):
            continue
        key=(row['case'],row['condition'],row['method'])
        curve=curves[key]
        if row['seconds'] is not None and row['r2'] is not None:
            curve.append((row['seconds'],row['r2']))
    for event in events:
        if event['r2'] is not None:
            curves[event['case'],event['condition'],'lattice_paid_prefix'].append((event['seconds'],event['r2']))
    return [dict(case=k[0],condition=k[1],method=k[2],threshold=t,
                 seconds=min((s for s,r2 in curve if r2>=t),default=None))
            for k,curve in curves.items() for t in targets]


def coverage_records(out,rows):
    """Include undefined, refused and pending cells in eligibility denominators."""
    common=out.parent.parent/(out.parent.name+'-design.json')
    if not common.is_file():
        return []
    found={(r['case'],r['condition'],r['method'],r['order']):r for r in rows}
    states=[]
    for job in load(common)['jobs']:
        name='--'.join(job['spec'])
        directory=out/'cases'/job['case_id']/name
        setup=directory/'condition.json'
        key=dict(case=job['case_id'],passage=job['passage_id'],condition=name)
        if not setup.is_file():
            states.append(dict(key,status='no_groups' if (directory/'done.json').is_file() else 'pending_condition'))
            continue
        d=load(setup)['d_prime']
        for r in range(1,d+1):
            methods=['lattice_canonical','lattice_projected','lattice_ksii','kernel_full_standalone',
                     'kernel_full_shared','kernel_sampled','kernel_sampled_shared','sobol_exact']
            if job['spex'] and r<=5:
                methods.append('spex')
            for method in methods:
                entry=found.get((job['case_id'],name,method,r))
                if entry:
                    status=entry.get('search_status') or entry.get('fit_status') or 'ok'
                    reason=entry.get('reason')
                else:
                    status='pending'
                    reason=None
                states.append(dict(key,method=method,order=r,status=status,reason=reason,
                    finite_r2=entry is not None and entry.get('r2') is not None))
    return states


def matched_figure(dest,aggregates):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(8.5,6.6),sharex=True)
    for family,comp,label in [('ksii','kernel_full_shared','k-SII vs Kernel, full grid'),
                              ('ksii','kernel_sampled_shared','k-SII vs Kernel, sampled'),
                              ('projected','sobol_exact','Walsh projection vs exact ANOVA')]:
        sub=[r for r in aggregates if r['lattice']==family and r['comparator']==comp]
        if not sub:
            continue
        for ax,metric,ref in zip(axes,('mean_time_ratio','mean_r2_delta'),(1,0)):
            ax.plot([v['order'] for v in sub],[v[metric] for v in sub],marker='o',label=label)
    axes[0].axhline(1,color='gray',ls='--');axes[0].set_ylabel('Lattice time / comparator time')
    axes[1].axhline(0,color='gray',ls='--');axes[1].set_ylabel('Lattice R² − comparator R²')
    axes[0].legend(fontsize=8);axes[1].set_xlabel('Requested interaction order')
    fig.suptitle('Comparisons using the same readout on each fitted function')
    fig.tight_layout();fig.savefig(dest/'matched_readouts.png',dpi=150);plt.close(fig)


def fixed_order_figure(dest, aggregates, coverage):
    """Compare the full lattice with one independently fitted Kernel order per request."""
    import matplotlib.pyplot as plt

    methods = [('kernel_sampled', 'Economical sample', '#2166ac', 'o'),
               ('kernel_full_standalone', 'Complete grid', '#a65319', 's')]
    rows = {method: {r['order']: r for r in aggregates
                     if r['lattice'] == 'ksii' and r['comparator'] == method}
            for method, *_ in methods}
    scheduled = [r['order'] for r in coverage if r.get('method') == 'lattice_ksii']
    available = [order for series in rows.values() for order in series]
    if not available:
        return
    orders = list(range(1, max(scheduled + available) + 1))
    fig, (time_ax, score_ax, counts_ax) = plt.subplots(
        3, 1, figsize=(8.8, 7.2), sharex=True, constrained_layout=True,
        gridspec_kw={'height_ratios': [2.2, 2.2, .75]})
    for j, (method, label, color, marker) in enumerate(methods):
        series = rows[method]
        for ax, metric in ((time_ax, 'mean_time_ratio'), (score_ax, 'mean_r2_delta')):
            values = [series.get(order, {}).get(metric, np.nan) for order in orders]
            ax.plot(orders, values, color=color, marker=marker, label=label)
        for order in orders:
            row = series.get(order)
            count = f"{row['n_passages']}/{row['n_pairs']}" if row else '0/0'
            counts_ax.text(order, 1-j, count, ha='center', va='center', color=color, fontsize=8)
    time_ax.axhline(1, color='.55', linestyle='--', linewidth=1)
    score_ax.axhline(0, color='.55', linestyle='--', linewidth=1)
    time_ax.set_ylabel('Lattice time / Kernel time')
    score_ax.set_ylabel('Lattice R² − Kernel R²')
    time_ax.legend(title='Standalone KernelSHAP-IQ fit', fontsize=9)
    counts_ax.set_title('Paired passages / conditions', loc='left', fontsize=9)
    counts_ax.set_yticks([1, 0], [m[1] for m in methods], fontsize=8)
    counts_ax.set_ylim(-.5, 1.5)
    counts_ax.set_xlim(.5, orders[-1]+.5)
    counts_ax.set_xticks(orders)
    counts_ax.set_xlabel('Single requested interaction order')
    counts_ax.tick_params(axis='y', length=0)
    for spine in counts_ax.spines.values():
        spine.set_visible(False)
    fig.suptitle('Full lattice versus one requested KernelSHAP-IQ order\n'
                 'Matched k-SII readout on fresh donors', fontsize=13)
    fig.savefig(dest/'fixed_order_crossover.png', dpi=150)
    plt.close(fig)


def first_crossovers(pairs):
    """Report observed first win and lower-order coverage for each paired curve."""
    grouped=defaultdict(list)
    for p in pairs:
        grouped[p['case'],p['condition'],p['lattice'],p['comparator']].append(p)
    output=[]
    for (cid,condition,family,comp),curve in grouped.items():
        curve.sort(key=lambda p:p['order'])
        for flag in ('faster','faster_within_002'):
            first=next((p for p in curve if p[flag]),None)
            output.append(dict(case=cid,condition=condition,lattice=family,comparator=comp,
                   criterion=flag,paired_orders=' '.join(str(p['order']) for p in curve),
                   reached=curve[0]['reached'],first_observed_order=first['order'] if first else None,
                   all_lower_orders_paired=(sum(p['order']<first['order'] for p in curve)==first['order']-1 if first else None),
                   earlier_observed_loss=any(not p[flag] and p['order']<first['order'] for p in curve) if first else None,
                   all_later_paired_wins=all(p[flag] for p in curve if p['order']>=first['order']) if first else None))
    return output


def joint_costs(rows):
    by=defaultdict(dict)
    for row in rows:
        by[row['case'],row['condition']][row['method']]=row
    output=[]
    for (case,condition),entries in by.items():
        for family in ('canonical','ksii','projected'):
            x=entries.get('lattice_'+family)
            if x is None or x['status']!='epsilon':
                continue
            for name in ('kernel_full_shared','kernel_sampled_shared','sobol_exact'):
                y=entries.get(name)
                if y and y['status'] in ('ok','same_as_full') and y['seconds']>0:
                    output.append(dict(case=case,condition=condition,d_prime=x['d_prime'],lattice=family,
                        comparator=name,lattice_seconds=x['seconds'],comparator_seconds=y['seconds'],
                        time_ratio=x['seconds']/y['seconds']))
    return output


def report(out):
    out=Path(out)
    if not out.is_dir():
        raise FileNotFoundError(f'No run directory at {out}')
    dest=out/'report'
    dest.mkdir(exist_ok=True)
    with (dest/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write_report(out, dest)


def _write_report(out, dest):
    rows,events,status,sensitivity,all_orders=collect(out)
    pairs=paired(rows)
    aggregates=summarize(pairs)
    coverage=coverage_records(out,rows)
    for name,data in [('fits',rows),('paid_checkpoints',events),('conditions',status),
                      ('sensitivities',sensitivity),('all_orders_cost',all_orders),
                      ('paired',pairs),('paired_by_order',aggregates),('observed_crossovers',first_crossovers(pairs)),
                      ('all_orders_paired',joint_costs(all_orders)),
                      ('paired_relative_to_stop',summarize([dict(p,order=p['order']-p['reached']) for p in pairs])),
                      ('coverage',coverage),('time_to_fidelity',matched_thresholds(rows,events)),('recovered_partial',recover_incomplete(out))]:
        write_csv(dest/(name+'.csv'),data)
    counts=dict(scheduled_conditions=(len({(r['case'],r['condition']) for r in coverage}) if coverage else None),conditions_seen=len(status),epsilon=sum(r.get('epsilon_reached') is True for r in status),
                frontier_exhausted=sum(r.get('lattice_status')=='frontier_exhausted' for r in status),
                finished=sum(r.get('study_complete',False) for r in status),
                primary_pairs=len(pairs),passages=len({r['passage'] for r in pairs}))
    (dest/'counts.json').write_text(json.dumps(counts,indent=2))
    if aggregates:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(8,6.6),sharex=True)
        for comp,label in [('kernel_full_shared','KernelSHAP-IQ, shared stages'),
                           ('kernel_sampled','KernelSHAP-IQ, economical design'),
                           ('kernel_sampled_shared','KernelSHAP-IQ, shared economical design'),
                           ('sobol_exact','Exact Sobol–ANOVA')]:
            a=[r for r in aggregates if r['lattice']=='canonical' and r['comparator']==comp]
            if a:
                for ax,metric in zip(axes,('mean_time_ratio','mean_r2_delta')):
                    ax.plot([v['order'] for v in a],[v[metric] for v in a],marker='o',label=label)
        axes[0].axhline(1,color='gray',ls='--');axes[0].set_ylabel('Lattice time / comparator time')
        axes[1].axhline(0,color='gray',ls='--');axes[1].set_ylabel('Lattice R² − comparator R²')
        axes[0].legend(fontsize=8);axes[1].set_xlabel('Requested maximum interaction order')
        fig.suptitle('Full converged lattice cost at every order')
        fig.tight_layout();fig.savefig(dest/'cost_and_fidelity.png',dpi=150);plt.close(fig)
        matched_figure(dest,aggregates)
        fixed_order_figure(dest,aggregates,coverage)
    print(json.dumps(counts),flush=True)
