"""Rebuild descriptive, matched-passage results from completed and partial scaling runs."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import tempfile

import numpy as np


BINS = ('1', '2', '3–4', '5–8', '9–16', '17–32', '33–64', '65–96', '97–128', '129+')
LIMITS = (1, 2, 4, 8, 16, 32, 64, 96, 128)
SCORES = ('r2', 'total_variation', 'rmse', 'mae', 'winner_agreement')
KEY = ('case_id', 'panel', 'law', 'grouping', 'density')
THRESHOLDS = (.80, .90, .95)


def _bin(d):
    return next((name for limit, name in zip(LIMITS,BINS) if d<=limit), BINS[-1])


def _median(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(finite)) if finite else None


def _clusters(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def _read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        if fields: writer.writeheader()
        writer.writerows(rows)


def _native_details(record):
    for key in ('model','prediction','native'):
        if isinstance(record.get(key),dict):
            return record[key]
    return record


def _evidence(record, native, condition, scores, key):
    from scaling_eval import rank_evidence
    geometry = native.get('geometry', native)
    positions = geometry.get('passage_positions',[])
    labels = geometry.get('evidence_positions',[])
    groups = condition.get('groups',[])
    if not groups and positions:
        groups = [[p] for p in positions]
    # Native package may return either the complete model-input sequence or the sliced passage.
    if len(scores) != len(groups) and groups and positions and len(scores)>max(positions):
        scores=[scores[p] for p in positions]
    saved=record.get('evidence') or {}
    if isinstance(saved.get(key),dict):
        saved=saved[key]
    elif key=='first':
        saved=record.get('first_evidence',{})
    elif key=='total':
        saved=record.get('total_evidence',saved)
    stats=(saved if 'average_precision' in saved else
           rank_evidence(groups,scores,positions,labels) if scores and len(groups)==len(scores) else {})
    if not stats: return {}
    offsets=geometry.get('offsets', native.get('offsets',[]))
    text=native.get('text','')
    highlighted=(record.get('span_removal') or record.get('removal') or {}).get('highlight_positions',[])
    if not highlighted and scores and len(groups)==len(scores):
        highlighted=groups[int(np.argmax(scores))]
    def token_text(pos):
        return ' '.join(text[offsets[i][0]:offsets[i][1]].strip() for i in pos if i<len(offsets)).strip()
    return dict(**stats, highlighted_text=token_text(highlighted), annotated_text=token_text(labels),
                highlighted_positions=' '.join(map(str,highlighted)))


def _row(identity, method, order, record):
    row=identity|dict(method=method, order=order, status=record.get('status','pending'))
    score=record.get('scores',{})
    for field in SCORES:
        for bank in ('fit','fresh','endpoint','original_fit','original_fresh','original_endpoint'):
            row[f'{bank}_{field}']=score.get(bank,{}).get(field)
        for flag in ('edited_wrong','edited_correct'):
            row[f'{flag}_{field}']=score.get(flag,{}).get('scores',{}).get(field)
    for flag in ('wrong','correct'):
        hybrid=record.get('hybrid_correctness',{}).get(flag,{})
        row['hybrid_'+flag+'_rows']=hybrid.get('count')
        for field in SCORES:
            row['hybrid_'+flag+'_'+field]=hybrid.get('scores',{}).get(field)
    for flag in ('edited_wrong','edited_correct'):
        row[flag+'_recipients']=score.get(flag,{}).get('recipients')
    for key in ('seconds','replay_seconds','replay_status','peak_gpu_bytes','reason','effective_degree','transform_seconds',
                'requested_degree','max_recovered_fourier_order','coalitions_requested','full_table_seconds',
                'truncation_seconds','mean_nonzero_terms_per_output','search_status','terms_count'):
        row[key]=record.get(key)
    for degree,count in enumerate(record.get('terms_by_order',[]),start=1):
        row[f'terms_order_{degree}']=count
    for key in ('search_seconds','computed_nodes','expanded_nodes','nonzero_terms_union',
                'search_anchor_r2','search_anchor_mse','search_anchor_variance','search_epsilon',
                'search_energy_cutoff','search_converged','eligible_terms','searched_terms',
                'search_fraction','retained_fraction'):
        row[key]=record.get(key)
    row['terms_count']=record.get('terms_count',record.get('retained_terms',record.get('n_terms')))
    if row['seconds'] is not None:
        row['total_seconds']=row['setup_seconds']+row['seconds']
    for key in ('model_rows','model_batches','model_tokens','unique_inputs','model_seconds'):
        row[key]=record.get('cost',{}).get(key)
        if row[key] is not None:
            row['total_'+key]=row['setup_'+key]+row[key]
    row['donor_reference_r2']=record.get('donor_reference',{}).get('r2')
    group_rm=record.get('removal',{})
    row['group_removal_delta']=group_rm.get('removal_delta')
    row['group_random_removal_delta']=group_rm.get('random_removal_delta')
    rm=record.get('span_removal',{})
    row['highlight_tokens']=rm.get('width')
    row['removal_delta']=rm.get('removal_delta')
    row['random_removal_delta']=rm.get('random_removal_delta')
    if all(row[k] is not None for k in ('removal_delta','random_removal_delta')):
        row['excess_removal']=row['removal_delta']-row['random_removal_delta']
    return row


def collect(out):
    out=Path(out)
    plan=_read(out/'plan.json')
    cfg=plan.get('config',plan.get('cfg',plan))
    methods=cfg.get('methods')
    if not methods:
        from scaling_methods import METHODS
        methods=METHODS
    jobs=plan.get('planned',plan.get('jobs',plan.get('cases')))
    if not isinstance(jobs,list): raise ValueError('Missing planned scaling cases in plan.json')
    conditions,rows,evidence,natives,native_indices=[],[],[],[],[]
    for job in jobs:
        cid=job.get('case_id',job.get('id'))
        root=out/'cases'/cid
        native=_read(root/'native.json')
        observed=_native_details(native)
        base={k:job[k] for k in ('task','passage_id','target_d')}
        base.update(case_id=cid,native_correct=observed.get('constrained_correct'))
        if native:
            natives.append(base|{k:observed.get(k) for k in ('constrained_prediction','gold_index','gold_rank',
                'top1_text','unrestricted_correct','answer_mass','choice_probs','choice_raw_probs')})
        native_sobol=_read(root/'native_interpreto.json')
        native_indices.append(base|dict(status=native_sobol.get('status','pending'),
                       seconds=native_sobol.get('seconds',native_sobol.get('runtime_seconds')))|
                       {k:native_sobol.get(k) for k in ('replacement_token_id','original_vocab','effective_vocab',
                                                        'original_focus_probability','effective_focus_probability')})
        if native_sobol:
            for kind in ('first','total'):
                vals=native_sobol.get('indices',{}).get(kind,native_sobol.get(kind,[]))
                if isinstance(vals,dict): vals=vals.get('scores',[])
                span=native_sobol.get('span_removal',{}).get(kind,{})
                result=_evidence(native_sobol|dict(span_removal=span,
                                 removal=native_sobol.get('audit',{}).get(kind,{})),native,{},vals,kind)
                if result and span:
                    result.update(removal_delta=span.get('removal_delta'),
                                  random_removal_delta=span.get('random_removal_delta'))
                    if all(result[key] is not None for key in ('removal_delta','random_removal_delta')):
                        result['excess_removal']=result['removal_delta']-result['random_removal_delta']
                if result: evidence.append(base|dict(method='interpreto_native_'+kind,order=0,
                                 panel='native',law='native',grouping='position',density='native')|result)
        for spec in job['specs']:
            directory=root/'--'.join(spec)
            setup=_read(directory/'condition.json')
            ident=base|dict(zip(('panel','law','grouping','density'),spec))
            ident.update(d=setup.get('d'),d_prime=setup.get('d_prime'),L=setup.get('L'),
                         native_correct=setup.get('native_correct',base['native_correct']),
                         setup_seconds=setup.get('setup_seconds') or 0)
            for k in ('model_rows','model_batches','model_tokens','unique_inputs','model_seconds'):
                ident['setup_'+k]=setup.get('setup_cost',{}).get(k,0) or 0
            status=setup.get('status','pending')
            conditions.append(ident|{'status':status})
            if status!='ok' or not ident['d_prime']:
                continue
            ident['bin']=_bin(ident['d_prime'])
            orders=[r for r in cfg.get('orders',range(1,6)) if r<=ident['d_prime']]
            actions=[(m,r) for m in methods for r in orders]+[('interpreto_matched',0)]
            if cfg.get('legacy') and ident['grouping']=='position':
                actions += [('lattice_legacy',r) for r in sorted({1,max(orders)})]
            old_truth=None
            for method,r in actions:
                record=_read(directory/f'{method}-{r}.json')
                # Older runs saved all probabilities, including the original recipient.
                if record.get('scores') and 'original_fresh' not in record['scores']:
                    pred_path=directory/f'{method}-{r}-pred.npz'
                    if pred_path.exists() and (directory/'truth.npz').exists():
                        from scaling_eval import original_prompt_scores
                        if old_truth is None:
                            with np.load(directory/'truth.npz') as data:
                                old_truth=(data['fit'][:,:1],data['fresh'][:,:1])
                        with np.load(pred_path) as data:
                            record['scores'].update(original_prompt_scores(*old_truth, data['prediction'][:,:1]))
                row=_row(ident,method,r,record)
                rows.append(row)
                if record.get('status')!='ok':
                    continue
                kinds=('first','total') if method=='interpreto_matched' else ('group_scores',)
                for k in kinds:
                    one=record | dict(span_removal=record.get('first_span_removal',{})) if k=='first' else record
                    attrs=_evidence(one,native,setup,record.get(k,[]),k)
                    span=one.get('span_removal',{})
                    drop,random_drop=span.get('removal_delta'),span.get('random_removal_delta')
                    if attrs:
                        evidence.append(ident|dict(method=method if k=='group_scores' else method+'_'+k,
                                        order=r,removal_delta=drop,random_removal_delta=random_drop,
                                        excess_removal=drop-random_drop if drop is not None and random_drop is not None else None)|attrs)
    return conditions,rows,evidence,natives,native_indices


def _views(rows):
    for r in rows:
        if r['order'] and r['method']!='lattice_legacy':
            yield r|{'view':'all_conditions'}
            if r['panel']=='all' and r['grouping']=='position' and r['density']=='standard':
                yield r|{'view':'all_token_position'}


def summaries(rows):
    keys=('view','method','bin','order')
    cells=[]
    for group, items in _clusters(_views(rows),keys).items():
        ok = [r for r in items if r['status']=='ok']
        cell = dict(zip(keys,group))
        cell.update(eligible=len(items),attempted=sum(r['status']!='pending' for r in items),completed=len(ok),
                    completion=len(ok)/len(items), passages=len({r['passage_id'] for r in items}),
                    scored_passages=len({r['passage_id'] for r in ok if r['fresh_r2'] is not None}),
                    scored=sum(r['fresh_r2'] is not None for r in ok))
        for metric in ('fresh_r2','fresh_total_variation','fresh_winner_agreement','original_fresh_r2',
                       'original_fresh_total_variation','original_endpoint_total_variation','total_seconds','seconds',
                       'replay_seconds','total_model_rows','total_model_tokens','model_batches','terms_count'):
            cell[metric]=_median(r.get(metric) for r in ok)
        caps=[r for r in ok if r.get('requested_degree') is not None and r.get('effective_degree') is not None]
        cell['degree_checks']=len(caps)
        cell['reduced_decoder_degree']=sum(r['effective_degree']<r['requested_degree'] for r in caps)
        cells.append(cell)
    return cells


def _paired_stats(values):
    by_doc=_clusters(values,('task','passage_id'))
    values=[(task,float(np.mean(group))) for (task,_), records in by_doc.items()
            if (group:=[r['value'] for r in records])]
    if not values:return dict(pairs=0,passages=0,estimate=None,ci_low=None,ci_high=None)
    strata=defaultdict(list)
    for task,v in values: strata[task].append(v)
    # Each passage has equal weight; resample passages within their original dataset.
    rng=np.random.default_rng(2026)
    draws=sum(rng.choice(vals,size=(1000,len(vals)),replace=True).sum(axis=1)
              for vals in strata.values())/len(values)
    bounds=np.quantile(draws,[.025,.975]) if all(len(v)>=2 for v in strata.values()) else (None,None)
    return dict(pairs=sum(map(len,by_doc.values())),passages=len(values),
                estimate=np.mean([v for _,v in values]),ci_low=bounds[0],ci_high=bounds[1])


def paired(rows):
    pairs=[]
    for key, items in _clusters(_views(rows),('view',)+KEY+('order',)).items():
        by={r['method']:r for r in items if r['status']=='ok'}
        left=by.get('lattice')
        if not left:continue
        for other in ('shapiq_kernel','spex','shapiq_spex'):
            right=by.get(other)
            if not right:continue
            for metric in ('fresh_r2','fresh_total_variation','original_fresh_r2',
                           'original_endpoint_total_variation','total_seconds','total_model_rows'):
                a,b=left.get(metric),right.get(metric)
                if a is None or b is None:continue
                pairs.append(dict(view=key[0],competitor=other,bin=left['bin'],order=left['order'],
                                  task=left['task'],passage_id=left['passage_id'],metric=metric,value=a-b))
    keys=('view','competitor','bin','order','metric')
    return [dict(zip(keys,k))|_paired_stats(group) for k,group in _clusters(pairs,keys).items()]


def paired_cost_fidelity(rows):
    """Share of matched fits where each method is faster and within the R² allowance."""
    groups=defaultdict(list)
    for key, items in _clusters(_views(rows),('view',)+KEY+('order',)).items():
        by_method={r['method']:r for r in items}
        ours=by_method.get('lattice')
        if not ours:
            continue
        for competitor in ('shapiq_kernel','spex'):
            other=by_method.get(competitor)
            if not other:
                continue
            for gap in (0.,.02):
                group=groups[key[0],ours['bin'],ours['order'],competitor,gap]
                ranks={}
                if all(r['status']=='ok' and r.get('total_seconds') is not None
                       and r.get('fresh_r2') is not None and np.isfinite(r['fresh_r2'])
                       for r in (ours,other)):
                    for label,a,b in [('lattice',ours,other),('competitor',other,ours)]:
                        ranks[label]=float(a['total_seconds'] < b['total_seconds']
                                           and a['fresh_r2'] >= b['fresh_r2']-gap)
                group.append(dict(task=ours['task'],passage_id=ours['passage_id'],**ranks))
    result=[]
    for (view,bin_name,order,competitor,gap), group in groups.items():
        comparable=[p for p in group if 'lattice' in p]
        for label in ('lattice','competitor'):
            events=[p|{'value':p[label]} for p in comparable]
            result.append(dict(view=view,bin=bin_name,order=order,competitor=competitor,
                               evaluated_method='lattice' if label=='lattice' else competitor,
                               allowed_r2_loss=gap,eligible_conditions=len(group),
                               missing_pairs=len(group)-len(comparable),
                               qualifying_conditions=sum(p[label]==1 for p in comparable))|_paired_stats(events))
    return result


def budget_envelopes(rows):
    """Retrospective best completed order within each observed standalone cost cap."""
    grids = {'total_seconds': (1,5,15,60,180,1200),
             'total_model_rows': (32,64,128,256,512,1024,4096,16384,32768,98304)}
    individual = []
    eligible = [r for r in rows if r['order'] and r['method'] != 'lattice_legacy']
    for ck, conditions in _clusters(eligible,KEY).items():
        first = conditions[0]
        identity = dict(zip(KEY,ck)) | {k:first[k] for k in ('task','passage_id','d','d_prime','bin')}
        by_method = _clusters(conditions,('method',))
        for cost,caps in grids.items():
            for cap in caps:
                selected=[]
                for (method,),fits in by_method.items():
                    completed=[f for f in fits if f['status']=='ok']
                    below=[f for f in completed if f.get(cost) is not None and f[cost]<=cap]
                    finite=[f for f in below if f.get('fresh_r2') is not None and np.isfinite(f['fresh_r2'])]
                    pending=sum(f['status']=='pending' for f in fits)
                    if finite:
                        # Prefer lower observed cost, then lower requested order on an exact R² tie.
                        best=min(finite,key=lambda f:(-f['fresh_r2'],f[cost],f['order']))
                        measured=dict(best_r2=best['fresh_r2'],selected_order=best['order'],
                                      selected_cost=best[cost],selected_tv=best.get('fresh_total_variation'))
                        status='measured'
                    else:
                        measured=dict(best_r2=None,selected_order=None,selected_cost=None,selected_tv=None)
                        status=('undefined_r2_within_budget' if below else 'completed_over_budget' if completed
                                else 'pending' if pending==len(fits) else 'no_completed_fit')
                    selected.append(identity|dict(method=method,cost=cost,budget=cap,status=status,
                                    eligible_orders=len(fits),completed_orders=len(completed),pending_orders=pending,
                                    completed_within_budget=len(below),scored_within_budget=len(finite))|measured)
                availability=dict(eligible_methods=len(selected),
                                  completed_methods=sum(v['completed_orders']>0 for v in selected),
                                  measured_methods_within_budget=sum(v['status']=='measured' for v in selected))
                individual.extend(r|availability for r in selected)

    summaries=[];differences=[]
    def views():
        for r in individual:
            yield r|{'view':'all_conditions'}
            if r['panel']=='all' and r['grouping']=='position' and r['density']=='standard':
                yield r|{'view':'all_token_position'}
    keys=('view','method','bin','cost','budget')
    for key, items in _clusters(views(),keys).items():
        valid = [r for r in items if r['status']=='measured']
        summaries.append(dict(zip(keys,key))|dict(
            eligible_conditions=len(items),conditions_with_completed_fit=sum(r['completed_orders']>0 for r in items),
            conditions_with_scored_fit_within_budget=len(valid),conditions_missing_within_budget=len(items)-len(valid),
            eligible_orders=sum(r['eligible_orders'] for r in items), completed_orders=sum(r['completed_orders'] for r in items),
            scored_orders_within_budget=sum(r['scored_within_budget'] for r in items),
            distinct_passages=len({r['passage_id'] for r in items}),
            measured_passages=len({r['passage_id'] for r in valid}),median_best_r2=_median(r['best_r2'] for r in valid)))
    peer_keys=('view','bin','cost','budget','competitor')
    comparisons=defaultdict(list)
    for key, items in _clusters(views(),('view','bin','cost','budget')+KEY).items():
        by={r['method']:r for r in items}
        for name in ('spex','shapiq_kernel'):
            if 'lattice' not in by or name not in by:continue
            ours,other=by['lattice'],by[name]
            delta=None if ours['best_r2'] is None or other['best_r2'] is None else ours['best_r2']-other['best_r2']
            comparisons[key[:4]+(name,)].append(dict(passage_id=ours['passage_id'],task=ours['task'],value=delta,
                                            lattice=ours['best_r2'] is not None,competitor=other['best_r2'] is not None))
    for key,items in comparisons.items():
        valid=[r for r in items if r['value'] is not None]
        differences.append(dict(zip(peer_keys,key))|dict(eligible_paired_conditions=len(items),
                lattice_measured=sum(r['lattice'] for r in items),
                competitor_measured=sum(r['competitor'] for r in items),paired_missing=len(items)-len(valid))|
                _paired_stats(valid))
    return individual,summaries,differences


def threshold_table(rows):
    keys=('view',)+KEY+('method',)
    per_condition=[]
    for k,items in _clusters(_views(rows),keys).items():
        first=items[0]
        for target in THRESHOLDS:
            hit=[r['total_seconds'] for r in items if r['status']=='ok' and r['fresh_r2'] is not None
                 and r['fresh_r2']>=target]
            per_condition.append(dict(view=k[0],method=first['method'],bin=first['bin'],threshold=target,
                                      any_hit=bool(hit),seconds=min(hit) if hit else None,
                                      resolved=bool(hit) or all(r['status']!='pending' for r in items),
                                      passage_id=first['passage_id']))
    keys=('view','method','bin','threshold')
    result=[]
    for k,items in _clusters(per_condition,keys).items():
        hit=sum(r['any_hit'] for r in items); resolved=sum(r['resolved'] for r in items)
        result.append(dict(zip(keys,k))|dict(eligible=len(items),resolved=resolved,hits=hit,
                          fraction_of_resolved=hit/resolved if resolved else None,
                          fraction_of_all=hit/len(items),fastest_tested_seconds_if_hit=_median(r['seconds'] for r in items)))
    return result


def _correctness(rows):
    result=[]
    for keys,items in _clusters(_views(rows),('view','method','bin','order')).items():
        items=[r for r in items if r['status']=='ok']
        for unit in ('native','edited','hybrid'):
            for correct in (True,False):
                if unit=='native':
                    use=[r for r in items if r['native_correct']==correct]
                    field='fresh_'
                elif unit=='edited':
                    field='edited_correct_' if correct else 'edited_wrong_'
                    use=[r for r in items if (r[field+'recipients'] or 0)>0]
                else:
                    field='hybrid_correct_' if correct else 'hybrid_wrong_'
                    use=[r for r in items if (r[field+'rows'] or 0)>0]
                result.append(dict(zip(('view','method','bin','order'),keys))|dict(
                    unit=unit,correct=correct,conditions=len(use),passages=len({r['passage_id'] for r in use}),
                    fresh_r2=_median(r[field+'r2'] for r in use),
                    fresh_tv=_median(r[field+'total_variation'] for r in use)))
    return result


def _heatmap(path, values, methods, title, *, diverging=False, unit=''):
    import matplotlib.pyplot as plt
    methods=sorted(methods)
    if not methods: return
    bins=[b for b in BINS if any((m,b,r) in values for m in methods for r in range(1,6))]
    if not bins:return
    grids=[np.asarray([[values.get((m,b,r),np.nan) for b in bins] for r in range(1,6)],dtype=float)
           for m in methods]
    valid=np.concatenate([a[np.isfinite(a)] for a in grids])
    if not len(valid):return
    low,high=valid.min(),valid.max()
    if diverging:
        high=max(abs(low),abs(high),1e-8);low=-high
    elif unit=='fraction': low,high=0,1
    elif unit=='R²': low,high=min(0,low),max(1,high)
    else: low,high=0,max(high,1e-8)
    ncols=min(len(methods),3);nr=(len(methods)+ncols-1)//ncols
    fig,axes=plt.subplots(nr,ncols,figsize=(4.4*ncols,3.3*nr+.5),squeeze=False,layout='constrained')
    palette=plt.get_cmap('RdBu' if diverging else 'Blues').with_extremes(bad='#ededed')
    for ax, grid,m in zip(axes.flat,grids,methods):
        im=ax.imshow(grid,cmap=palette,aspect='auto',origin='lower',vmin=low,vmax=high)
        ax.set(xticks=range(len(bins)),xticklabels=bins,yticks=range(5),yticklabels=range(1,6),
               xlabel="Feature count d′",ylabel='Maximum order r',title=m)
        ax.tick_params(axis='x',rotation=40,labelsize=8)
        if len(bins)<=6:
            for i,j in zip(*np.where(np.isfinite(grid))):
                t=(grid[i,j]-low)/(high-low)
                ink='white' if ((diverging and (t<.12 or t>.88)) or (not diverging and t>.70)) else '#192123'
                ax.text(j,i,f'{grid[i,j]:.2g}',ha='center',va='center',fontsize=7,color=ink)
    for ax in list(axes.flat)[len(methods):]:ax.remove()
    fig.colorbar(im,ax=list(axes.flat)[:len(methods)],shrink=.75,label=unit)
    fig.suptitle(title,fontsize=13)
    fig.savefig(path,dpi=130);plt.close(fig)


def _figures(folder,cells,paired_rows,rows,conditions,evidence,model):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for view in ('all_token_position','all_conditions'):
        observed=[c for c in cells if c['view']==view]
        methods={c['method'] for c in observed}
        subtitle='All positional tokens' if view=='all_token_position' else 'All planned condition types'
        metric_names={'fresh_r2':'Edited recipients · fresh-donor reconstruction','fresh_total_variation':'Edited recipients · fresh-donor total variation','original_fresh_r2':'Original prompt · fresh-donor reconstruction','total_seconds':'Time including grouping','completion':'Fraction completed'}
        for metric,unit in [('fresh_r2','R²'),('original_fresh_r2','R²'),('fresh_total_variation','TV'),('total_seconds','seconds'),('completion','fraction')]:
            values={(c['method'],c['bin'],c['order']):c[metric] for c in observed if c[metric] is not None}
            _heatmap(folder/f'{view}_{metric}.png',values,methods,f'{model} · {subtitle} · {metric_names[metric]}',unit=unit)
        for metric,unit in [('fresh_r2','R² difference'),('total_seconds','seconds difference')]:
            data=[r for r in paired_rows if r['view']==view and r['metric']==metric]
            values={(r['competitor'],r['bin'],r['order']):r['estimate'] for r in data}
            _heatmap(folder/f'{view}_paired_{metric}.png',values,{r['competitor'] for r in data},
                     f'{model} · {subtitle} · lattice minus comparator',diverging=True,unit=unit)
    data=[c for c in conditions if c['status']=='ok' and c['density']=='standard']
    if data:
        fig,ax=plt.subplots(figsize=(7,4.6),layout='constrained')
        for (panel,name), items in sorted(_clusters(data,('panel','grouping')).items()):
            values=sorted((key[0],_median(r['d_prime'] for r in part)) for key,part in _clusters(items,('target_d',)).items())
            ax.plot([x for x,y in values],[y for x,y in values],'.-',lw=1,
                    label=panel+' / '+name)
        ax.set(xlabel='Target sentence / passage length d (tokens)',ylabel="Median groups d′",title=f'{model} · groups after token selection')
        ax.legend(fontsize=6,bbox_to_anchor=(1,1),loc='upper left');fig.savefig(folder/'length_and_group_count.png',dpi=150);plt.close(fig)
    # Positional and fixed-d′ estimates are drawn separately, at the same declared r.
    for condition, data in [
            ('position',[r for r in rows if r['panel']=='all' and r['grouping']=='position']),
            ('fixed8',[r for r in rows if r['panel']=='all' and r['grouping']=='contiguous_8'])]:
        data=[r for r in data if r['density']=='standard' and r['status']=='ok' and
              r['order'] in (1,3,5) and r['method'] in ('lattice','shapiq_kernel','spex','shapiq_spex')]
        if data:
            fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained',squeeze=False)
            for col,degree in enumerate((1,3,5)):
                chosen=[r for r in data if r['order']==degree]
                for (method,), part in _clusters(chosen,('method',)).items():
                    groups=sorted(_clusters(part,('target_d',)).items())
                    for ax,metric,lab in zip(axes[:,col],('total_seconds','fresh_r2'),('Seconds incl. grouping','Fresh-donor R²')):
                        ax.plot([_median(r['d'] for r in v) for _,v in groups],
                                [_median(r.get(metric) for r in v) for _,v in groups],'o-',label=method)
                        ax.set(xlabel='Measured token length d',ylabel=lab)
                axes[0,col].set_title(f'Order {degree}')
            legend=next((ax for ax in axes.flat if ax.get_legend_handles_labels()[0]),None)
            if legend:legend.legend(fontsize=7)
            fig.suptitle(f'{model} · '+('One feature per token' if condition=='position' else 'Eight contiguous groups'))
            fig.savefig(folder/f'{condition}_time_fidelity_by_length.png',dpi=145);plt.close(fig)
    data=[r for r in rows if r['status']=='ok' and r['panel']=='all' and r['grouping']=='position'
          and r['density']=='standard' and r['fresh_r2'] is not None]
    if data:
        fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
        for (method,), part in _clusters(data,('method',)).items():
            summary=_clusters(part,('bin','order'))
            for ax,key,label in zip(axes,('total_model_rows','total_seconds','terms_count'),
                                    ('Physical inputs incl. grouping','Seconds incl. grouping','Retained terms')):
                points=[(_median(r.get(key) for r in group),_median(r['fresh_r2'] for r in group)) for group in summary.values()]
                points=[(x,y) for x,y in points if x is not None]
                if points: ax.scatter(*zip(*points),s=16,label=method,alpha=.72)
                ax.set(xlabel=label,ylabel='Fresh-donor R²')
        axes[-1].legend(fontsize=6);fig.suptitle(f'{model} · positional tokens · one median per feature-count bin and order')
        fig.savefig(folder/'fidelity_and_cost.png',dpi=145);plt.close(fig)
    correct_rows=[r for r in rows if r['panel']=='all' and r['grouping']=='position'
                  and r['density']=='standard' and r['status']=='ok' and r['order']>0
                  and r['method'] in ('spex','shapiq_kernel','lattice','sobol')]
    if correct_rows:
        fig,axes=plt.subplots(1,3,figsize=(13.6,4.4),layout='constrained')
        for ax,unit in zip(axes,('native','edited','hybrid')):
            for (method,), part in sorted(_clusters(correct_rows,('method',)).items()):
                for correct,style in ((True,'-'),(False,'--')):
                    pts=[]
                    for (order,), group in sorted(_clusters(part,('order',)).items()):
                        if unit=='native':
                            vals=[r['fresh_r2'] for r in group if r['native_correct']==correct]
                        else:
                            key=f"{unit}_{'correct' if correct else 'wrong'}_r2"
                            vals=[r[key] for r in group]
                        if (val:=_median(vals)) is not None: pts.append((order,val))
                    if pts: ax.plot(*zip(*pts),style,marker='.',label=f"{method}, {'right' if correct else 'wrong'}")
            ax.set(xlabel='Maximum interaction order',ylabel='Median fresh-donor R²',
                   title={'native':'Original answer','edited':'Edited recipient answer','hybrid':'Individual hybrid answer'}[unit],xticks=range(1,6))
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=6)
        fig.suptitle(f'{model} · fidelity by model correctness · positional tokens')
        fig.savefig(folder/'correctness_and_fidelity.png',dpi=145);plt.close(fig)
    if evidence:
        groups=sorted(_clusters(evidence,('method',)).items())
        names=[k[0] for k,_ in groups];avg=[_median(r['average_precision'] for r in g) for _,g in groups]
        prev=[_median(r['evidence_prevalence'] for r in g) for _,g in groups]
        fig,ax=plt.subplots(figsize=(7,max(2.8,.4*len(groups)+1)),layout='constrained')
        ax.barh(names,avg,color='#406795',label='Average precision')
        ax.scatter(prev,names,c='#b65626',label='Evidence prevalence',zorder=3)
        ax.set(xlim=(0,1),xlabel='Median across available explanations',title=f'{model} · human evidence alignment')
        ax.legend(fontsize=8);fig.savefig(folder/'evidence_alignment.png',dpi=145);plt.close(fig)


def _model_performance(records):
    groups=_clusters(records,('task','target_d'))
    combined=_clusters([r|{'task':'all tasks'} for r in records],('task','target_d'))
    output=[]
    for keys, values in sorted((groups|combined).items()):
        obs=[r for r in values if r['native_correct'] is not None]
        if not obs:continue
        output.append(dict(task=keys[0],target_d=keys[1],passages=len(obs),
                           model_accuracy=sum(bool(r['native_correct']) for r in obs)/len(obs),
                           median_gold_rank=_median(r['gold_rank'] for r in obs),
                           median_answer_mass=_median(r['answer_mass'] for r in obs)))
    return output


def _sensitivity_outputs(out, conditions):
    """Expose the actual native and matched first/total indices in identical long form."""
    seen=set()
    for c in conditions:
        base=out/'cases'/c['case_id']
        ident={k:c[k] for k in ('case_id','passage_id','task')}
        if c['case_id'] not in seen:
            seen.add(c['case_id'])
            native=_read(base/'native_interpreto.json')
            vectors=native.get('indices',{})
            for j,(first,total) in enumerate(zip(vectors.get('first',[]),vectors.get('total',[]),strict=True)):
                pos=native.get('passage_positions',list(range(len(vectors['first']))))[j]
                yield ident|dict(panel='native',law='native',grouping='position',density='native',
                            method='interpreto_native',group=j,positions=str(pos),first=first,total=total)
        if c['status']!='ok': continue
        spec={k:c[k] for k in ('panel','law','grouping','density')}
        directory=base/'--'.join(spec.values())
        match=_read(directory/'interpreto_matched-0.json')
        if match.get('status')!='ok':continue
        groups=_read(directory/'condition.json')['groups']
        for j,(g,first,total) in enumerate(zip(groups,match['first'],match['total'],strict=True)):
            yield ident|spec|dict(method='interpreto_matched',group=j,
                positions=' '.join(map(str,g)),first=first,total=total)


def _legacy_comparison(rows):
    results=[]
    for _,items in _clusters(rows,KEY+('order',)).items():
        by={r['method']:r for r in items}
        if 'lattice_legacy' not in by or 'lattice' not in by:continue
        before=by['lattice_legacy'];after=by['lattice']
        record={k:after[k] for k in KEY+('order','d','d_prime','L','passage_id')}
        record.update(legacy_status=before['status'],optimized_status=after['status'])
        if before['status']==after['status']=='ok':
            for key in ('seconds','model_rows','model_batches','terms_count','fresh_r2'):
                record['legacy_'+key]=before.get(key);record['optimized_'+key]=after.get(key)
            if before['seconds'] and after['seconds']:record['speedup']=before['seconds']/after['seconds']
        results.append(record)
    return results


def report(out):
    """Report one model and one split. No model or dataset downloads are needed."""
    out=Path(out)
    conditions,rows,evidence,native,native_indices=collect(out)
    model=_read(out/'plan.json').get('model',out.parent.name)
    if isinstance(model,dict):model=model.get('model',str(model))
    cells=summaries(rows); pairs=paired(rows)
    dest=out/'report';dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        folder=Path(scratch)
        _write(folder/'conditions.csv',conditions);_write(folder/'fits.csv',rows)
        _write(folder/'heatmap_cells.csv',cells);_write(folder/'paired_differences.csv',pairs)
        _write(folder/'paired_cost_fidelity.csv',paired_cost_fidelity(rows))
        _write(folder/'time_to_fidelity.csv',threshold_table(rows))
        operating_points,budget_cells,budget_pairs=budget_envelopes(rows)
        _write(folder/'fixed_budget_conditions.csv',operating_points)
        _write(folder/'fixed_budget_summary.csv',budget_cells)
        _write(folder/'fixed_budget_paired_r2.csv',budget_pairs)
        _write(folder/'correctness_and_fidelity.csv',_correctness(rows))
        _write(folder/'native_model_performance.csv',native)
        _write(folder/'model_accuracy_by_length.csv',_model_performance(native))
        _write(folder/'sensitivity_indices.csv',list(_sensitivity_outputs(out,conditions)))
        _write(folder/'lattice_optimization.csv',_legacy_comparison(rows))
        _write(folder/'batch_precision.csv',[_read(p) for p in sorted((out/'numerics').glob('length-*.json'))])
        _write(folder/'interpreto_native_coverage.csv',native_indices)
        _write(folder/'annotated_evidence.csv',evidence)
        coverage=[]
        for key,g in _clusters(conditions,('panel','law','grouping','density','target_d','status')).items():
            coverage.append(dict(zip(('panel','law','grouping','density','target_d','status'),key))|
                            dict(conditions=len(g),passages=len({r['passage_id'] for r in g})))
        _write(folder/'condition_coverage.csv',coverage)
        exact=[]
        for k,g in _clusters(rows,('panel','law','grouping','density','bin','method','order','status')).items():
            exact.append(dict(zip(('panel','law','grouping','density','bin','method','order','status'),k))|
                         dict(conditions=len(g),passages=len({r['passage_id'] for r in g})))
        _write(folder/'fit_coverage.csv',exact)
        # Find examples where alignment and intervention give differing indications.
        choices=[r for r in evidence if r.get('excess_removal') is not None]
        choices.sort(key=lambda r:(-abs(r['average_precision']-r['evidence_prevalence']),r['case_id']))
        examples=[]; seen=set()
        for r in choices:
            alignment=r['average_precision']-r['evidence_prevalence']
            if alignment*r['excess_removal']<0 and r['case_id'] not in seen:
                examples.append(r); seen.add(r['case_id'])
        _write(folder/'evidence_disagreements.csv',examples)
        blocks=[]
        for r in examples[:12]:
            blocks.append(f"<h3>{escape(r['case_id'])} · {escape(r['method'])}</h3>"
                          f"<p>Highlighted: {escape(r['highlighted_text'])}</p>"
                          f"<p>Annotated: {escape(r['annotated_text'])}</p>"
                          f"<p>Evidence AP {r['average_precision']:.3f}, prevalence {r['evidence_prevalence']:.3f}, "
                          f"excess probability change {r['excess_removal']:+.4f}.</p>")
        (folder/'evidence_examples.html').write_text('<meta charset="utf-8"><h1>Evidence and deletion disagree</h1>'
            +(''.join(blocks) if blocks else '<p>No eligible disagreement has been measured yet.</p>'))
        _figures(folder,cells,pairs,rows,conditions,evidence,model)
        counts=dict(planned_conditions=len(conditions),condition_status=dict(Counter(r['status'] for r in conditions)),
                    eligible_method_orders=len(rows),fit_status=dict(Counter(r['status'] for r in rows)),
                    distinct_planned_passages=len({r['passage_id'] for r in conditions}))
        (folder/'counts.json').write_text(json.dumps(counts,indent=2))
        (folder/'README.md').write_text(
            '# Scaling results\n\nStart with the all-token position heatmaps. Their x-axis is measured feature count after grouping and their y-axis is maximum interaction order. The all-conditions figures pool distinct donor, grouping and density conditions; fits.csv and fit_coverage.csv retain these factors. Grey cells lack an eligible measurement. The order axis is the requested maximum order. The reduced_decoder_degree column counts SPEX fits that used a lower internal decoder degree at their allocated budget. An R² can be negative or undefined for a constant target.\n\n'
            'conditions.csv includes every planned grouping. A missing or unsuccessful grouping has unknown or empty dimension and enters the setup coverage table. Eligible fit counts start only after a nonempty partition is known. Each cold time includes grouping setup, discovery, fitting and prediction. Uncertainty for paired differences uses the mean paired difference within passage, followed by 1,000 stratified passage bootstrap draws. Positive R² differences favor lattice; negative TV and time differences favor lattice. CIs require two passages per contributing dataset.\n\n'
            'fits.csv distinguishes the anchor stopping score (search_anchor_r2), reconstruction on edited recipients (fit_r2 and fresh_r2), and reconstruction across masks of the original prompt (original_fit_r2 and original_fresh_r2). original_endpoint_total_variation describes the single, intact prediction. R² for that single vector is undefined. search_fraction and retained_fraction count nonempty subsets relative to all terms allowed at the requested order. Search diagnostics require a run that recorded them.\n\n'
            'paired_cost_fidelity.csv measures how often either method was strictly faster, including grouping, with equal or better fresh-donor R² or within 0.02 R² of its peer. It compares identical conditions and requested orders. The estimate gives each passage equal weight. Missing fits and raw qualifying counts are reported separately. The 0.02 allowance is a descriptive sensitivity analysis.\n\n'
            'time_to_fidelity.csv uses the fastest completed tested order reaching each threshold per condition. This is a retrospective operating point, not measured within-fit time to convergence. Resolved includes conditions with a hit and conditions with all eligible orders closed; pending is explicit. Correctness summaries distinguish the original answer, the edited recipient answer, and the actual model choice on each individual edited hybrid. For individual hybrids the donor-mean surrogate is compared with the model on that physical input, so error includes donor variability. Donor edits can change the label itself.\n\n'
            'fixed_budget_conditions.csv selects the best measured fresh-donor R² across completed independent orders in each condition under each listed standalone wall-time or physical-row ceiling. Both include paid grouping setup. Ties favor lower observed cost, then lower order. selected_tv is for the R²-selected fit. These are retrospective upper envelopes of measured fits; they give no prospective selection guarantee. No curve is interpolated or extrapolated. fixed_budget_summary.csv exposes eligible, completed and under-budget counts. fixed_budget_paired_r2.csv compares only identical conditions and cost ceilings with two measured values and reports stratified passage bootstrap intervals; cells without a pair retain empty estimates and their exact missing counts.\n\n'
            'Evidence alignment uses native-winning-token importance, average precision and equal-token-budget recall. Native Interpreto has its own replacement and computational scope. Native and matched Sobol rankings do not supply a reconstruction R². Evidence disagreements compare AP minus passage evidence prevalence with highlighted removal minus a matched random removal.\n')
        for file in folder.iterdir():file.replace(dest/file.name)
    return dest
