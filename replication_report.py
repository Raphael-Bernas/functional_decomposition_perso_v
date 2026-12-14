"""Common-passage statistics for the fresh three-model deletion replication."""
import fcntl
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from deletion_extended_report import PRIMARY, FRACTIONS, check_seed, compact_thresholds, read
from frontier_store import identity, save
from models import PAPER_MODELS

METHODS = sorted(PRIMARY | {'proxyshap'})
TARGET = .90
METRICS = ['audit_r2', 'queries', 'nonzero', 'terms_per_evaluation', 'local_tv',
           'uniform_r2', 'audit_r2_p65', 'audit_r2_p90']
KEYS = ['case', 'model', 'd', 'task', 'span_kind', 'method']
FIXED = 'fixed budget'
TARGET_LABEL = 'cheapest observed R2 >= .90'


def case_rows(root, case, panel_sha):
    cid, dimension = case['id'], case['d']
    descriptor = dict(case=cid, d=dimension, task=case['task'], span_kind=case['span_kind'])
    status = {}
    seeds, display, energy = [], [], []
    for model in PAPER_MODELS:
        path = root/model/'cases'/cid
        done = path/'done.json'
        if not done.exists():
            status[model] = 'partial' if path.is_dir() else 'pending'
            continue
        receipt = read(done)
        if (receipt['case'], receipt['d'], receipt['seeds'], receipt['panel_sha256']) != (cid, dimension, [0,1], panel_sha):
            raise ValueError(f'Inconsistent completion receipt at {done}')
        status[model] = 'scored'
        for rep in (0, 1):
            result = read(path/f'seed-{rep}'/'result.json')
            check_seed(result, cid, dimension, rep)
            if not result['include_proxy']:
                raise ValueError(f'Missing ProxySHAP for {model}/{cid}')
            if result['status'] != 'ok':
                status[model] = 'undefined'
                continue
            if rep == 0:
                energy.extend(dict(**descriptor, model=model, order=int(k), variance_share=v)
                              for k,v in result['truth']['variance_share_by_order'].items())
            for row in result['fits']:
                seeds.append(dict(**descriptor, model=model, replicate=rep, method=row['method'],
                    budget=row['budget'], budget_fraction=row['budget_fraction'],
                    **{k: row[k] for k in METRICS if k != 'terms_per_evaluation'},
                    order=row['order'], common_unseen_n=row['common_unseen_n'],
                    common_unseen_mass=row['common_unseen_mass'], common_unseen_r2=row['common_unseen_r2'],
                    terms_per_evaluation=row['nonzero']/row['queries']))
            for row in compact_thresholds(result):
                display.append(dict(**descriptor, model=model, replicate=rep, **row))
    joint = all(v == 'scored' for v in status.values())
    return dict(**descriptor, **status, scored_in_all_three=joint), seeds if joint else [], display if joint else [], energy if joint else []


def passage_metrics(seed):
    """Match the original .90 table, including the seed-level ratio and target selection."""
    keys = [*KEYS, 'budget_fraction']
    fixed = seed.groupby(keys, as_index=False)[METRICS].mean().assign(condition=FIXED)
    attained = (seed.loc[seed.audit_r2 >= TARGET].sort_values(['queries','budget'])
                .drop_duplicates([*KEYS,'replicate']))
    attained = attained.loc[attained.groupby(KEYS)['replicate'].transform('size').eq(2)]
    target = attained.groupby(KEYS, as_index=False)[METRICS].mean().assign(budget_fraction=0., condition=TARGET_LABEL)
    return pd.concat([fixed, target], ignore_index=True)


def summarize(passage, coverage, strata=()):
    keys = ['condition','budget_fraction','model','method',*strata]
    groups = passage.groupby(keys)
    stats = groups[METRICS].agg(['mean','std','median'])
    stats.columns = ['_'.join(pair) for pair in stats.columns]
    stats['scored'] = groups.size()
    # Display an explicit zero and a denominator when a method never reaches .90.
    fractions = pd.DataFrame([(FIXED, f/16) for f in FRACTIONS]+[(TARGET_LABEL,0.)],
                             columns=['condition','budget_fraction'])
    cells = fractions.merge(pd.DataFrame({'model':PAPER_MODELS}), how='cross').merge(
        pd.DataFrame({'method':METHODS}), how='cross')
    if strata:
        total = coverage.groupby(list(strata),as_index=False).agg(
            planned=('case','size'), scored_all_models=('scored_in_all_three','sum'))
        cells = cells.merge(total, how='cross')
    else:
        cells = cells.assign(planned=len(coverage), scored_all_models=int(coverage.scored_in_all_three.sum()))
    out = cells.merge(stats.reset_index(), on=keys, how='left')
    out['scored'] = out.scored.fillna(0).astype(int)
    return out


def paired_differences(passage):
    """Descriptive contrasts; primary intervals resample paired passages within each task × d cell."""
    key = ['case','d','task','span_kind','condition','budget_fraction','model']
    a = passage.loc[passage.method.eq('centered'), [*key,*METRICS]]
    b = passage.loc[~passage.method.eq('centered')].merge(a,on=key,suffixes=('','_lat'),validate='many_to_one')
    result = []
    for (model, condition, frac, method), g in b.groupby(['model','condition','budget_fraction','method']):
        g = g.sort_values(['task','d','case']).reset_index(drop=True)
        metrics = ['audit_r2','queries','nonzero','terms_per_evaluation','uniform_r2','audit_r2_p65','audit_r2_p90']
        dif = g[[c+'_lat' for c in metrics]].to_numpy() - g[metrics].to_numpy()
        q, t = dif[:,1], dif[:,2]
        row = dict(model=model, condition=condition, budget_fraction=frac, comparator=method,
                   paired=len(g), fewer_inputs=int((q<0).sum()), fewer_terms=int((t<0).sum()),
                   fewer_terms_per_input=int((dif[:,3]<-1e-12).sum()), both=int(((q<0)&(t<0)).sum()),
                   either=int(((q<0)|(t<0)).sum()))
        primary = method == 'kernel' and (condition == TARGET_LABEL or (condition == FIXED and frac == .875))
        if primary and len(g) >= 2:
            rng = np.random.default_rng(20261216)
            total = np.zeros((2000,len(metrics)))
            for ix in g.groupby(['task','d']).indices.values():
                for offset in range(0,len(total),100):
                    draw = rng.choice(ix,size=(100,len(ix)),replace=True)
                    total[offset:offset+100] += dif[draw].sum(axis=1)
            lo,hi = np.quantile(total/len(g),[.025,.975],axis=0)
        for k,m in enumerate(metrics):
            row[m+'_lattice_minus_other_mean'] = float(dif[:,k].mean())
            row[m+'_lattice_minus_other_sd'] = float(dif[:,k].std(ddof=1)) if len(g)>1 else None
            if primary and len(g)>=2:
                row[m+'_low_95'],row[m+'_high_95'] = lo[k],hi[k]
        result.append(row)
    return pd.DataFrame(result)


def build_report(root, panel=None):
    root = Path(root)
    folder = root/'report'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_report(root, panel or read(root/'design/panel.json'))


def _build_report(root, panel):
    if identity({k:v for k,v in panel.items() if k != 'sha256'}) != panel['sha256']:
        raise ValueError('Replication report requires the original frozen panel.')
    outfile = root/'report'
    outfile.mkdir(parents=True,exist_ok=True)
    records, seeds, display, energy = [], [], [], []
    for case in panel['cases']:
        cov, fits, terms, shares = case_rows(root, case, panel['sha256'])
        records.append(cov)
        seeds.extend(fits)
        display.extend(terms)
        energy.extend(shares)
    coverage = pd.DataFrame(records)
    joint = int(coverage.scored_in_all_three.sum())
    counts = dict(panel_sha256=panel['sha256'], planned=len(coverage), fully_scored_three_models=joint,
                  per_model_status={m:coverage[m].value_counts().to_dict() for m in PAPER_MODELS},
                  complete_three_model_seed_fits=len(seeds), target=TARGET)
    tables = {'coverage':coverage}
    if joint:
        raw = pd.DataFrame(seeds)
        if len(raw) != joint*len(PAPER_MODELS)*2*len(METHODS)*len(FRACTIONS):
            raise ValueError('Incomplete joint fits')
        passage = passage_metrics(raw)
        tables.update(seed_fits=raw, passage_fits=passage, paper=summarize(passage,coverage),
                      paper_by_dimension=summarize(passage,coverage,['d']),
                      paper_by_task=summarize(passage,coverage,['task']),
                      paper_by_span=summarize(passage,coverage,['span_kind']),
                      paired=paired_differences(passage), common_basis_targets=pd.DataFrame(display),
                      variance_by_order=pd.DataFrame(energy))
    with tempfile.TemporaryDirectory(dir=outfile) as tmpdir:
        tmp = Path(tmpdir)
        for label, frame in tables.items():
            name = label+'.csv'
            frame.to_csv(tmp/name,index=False)
            (tmp/name).replace(outfile/name)
    save(outfile/'counts.json',counts)
    return outfile
