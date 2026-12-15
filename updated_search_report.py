"""Matched replication tables for all searches on the frozen deletion games."""
import csv
import fcntl
import gzip
import json
import math
from pathlib import Path
import tempfile

import pandas as pd

from deletion_extended_report import FRACTIONS, PRIMARY
from frontier_store import identity, save
from models import PAPER_MODELS

SEARCHES = ('centered', 'original', 'parent_centered', 'parent_original', 'vin_centered', 'vin_original')
METHODS = (*SEARCHES, *sorted((PRIMARY | {'proxyshap'}) - set(SEARCHES)))
BUDGETS = tuple(n/16 for n in FRACTIONS)
EPSILONS = (.10, .05, .01)
FIXED = 'fixed budget'
TARGET = 'cheapest observed R2 >= .90'
METRICS = ['audit_r2', 'queries', 'nonzero', 'terms_per_evaluation', 'order', 'local_tv',
           'uniform_r2', 'audit_r2_p65', 'audit_r2_p90']
NATIVE_METRICS = ['audit_r2', 'fit_queries', 'n_terms', 'nonzero', 'terms_per_evaluation',
                  'computed', 'reached_order', 'anchor_r2', 'local_tv', 'uniform_r2']
META = ['cohort', 'model', 'case', 'd', 'task', 'span_kind']
GROUP = ['cohort', 'model', 'condition', 'budget_fraction']


def _validate(shard, case, cohort, model, rep, protocol_sha=None):
    cid, d = case['id'], case['d']
    ident = (cid, d, cohort.name, cohort.panel_sha256, model, rep, case['task'], case['span_kind'])
    signed = shard.get('result_sha256')
    if not signed or signed != identity({k:v for k,v in shard.items() if k != 'result_sha256'}):
        raise ValueError(f'{cid}: shard checksum mismatch ({model}, seed {rep})')
    if protocol_sha is not None and shard.get('protocol_sha256') != protocol_sha:
        raise ValueError(f'{cid}: shard belongs to a different study plan')
    fields = ('case', 'd', 'cohort', 'panel_sha256', 'model', 'replicate', 'task', 'span_kind')
    if tuple(shard.get(x) for x in fields) != ident:
        raise ValueError(f'{cid}: shard identity mismatch ({model}, seed {rep})')
    fits, native = {}, {}
    size = 1 << d
    for row in shard['fits']:
        m, b = row['method'], row['budget_fraction']
        if ((m, b) in fits or row['budget'] != b*size or not 1 <= row['queries'] <= row['budget']
                or not math.isfinite(row['audit_r2']) or not 0 <= row['nonzero'] < size):
            raise ValueError(f'{cid}: invalid fixed-budget row for {m} at {b}')
        fits[m, b] = dict(row, terms_per_evaluation=row['nonzero']/row['queries'])
    if set(fits) != {(m, b) for m in METHODS for b in BUDGETS}:
        raise ValueError(f'{cid}: incomplete fixed-budget design')
    for row in shard['native']:
        key = row['method'], row['epsilon']
        if key in native or type(row['reached']) is not bool or not 1 <= row['fit_queries'] <= size:
            raise ValueError(f'{cid}: invalid native checkpoint {key}')
        native[key] = dict(row, terms_per_evaluation=row['nonzero']/row['fit_queries'])
    if set(native) != {(m, e) for m in SEARCHES for e in EPSILONS}:
        raise ValueError(f'{cid}: incomplete native checkpoints')
    return fits, native


def _means(a, b, metrics):
    # A passage statistic requires both seeds, including for auxiliary scores.
    return tuple((a[k]+b[k])/2 if a.get(k) is not None and b.get(k) is not None else None
                 for k in metrics)


def _passage(seedfits, native, meta, seed_writer):
    first, second = seedfits
    rows, stops = [], []
    for rep, fit in enumerate(seedfits):
        for (m, frac), x in fit.items():
            seed_writer.writerow((*meta, rep, m, frac, x['budget'], *(x.get(k) for k in METRICS)))
    for m in METHODS:
        for frac in BUDGETS:
            a, b = first[m, frac], second[m, frac]
            rows.append((*meta, m, FIXED, frac, *_means(a, b, METRICS)))
        # The two replicates can reach the same target at different budgets.
        best = [min((fit[m, f] for f in BUDGETS if fit[m, f]['audit_r2'] >= .90),
                    key=lambda r: (r['queries'], r['budget']), default=None) for fit in seedfits]
        if all(r is not None for r in best):
            rows.append((*meta, m, TARGET, 0., *_means(*best, METRICS)))
    for m in SEARCHES:
        for eps in EPSILONS:
            a, b = (s[m, eps] for s in native)
            stops.append((*meta, m, eps, int(a['reached'])+int(b['reached']), *_means(a, b, NATIVE_METRICS)))
    return rows, stops


def _stats(data, keys, metrics):
    groups = data.groupby(keys, observed=True, sort=False)
    vals = groups[metrics].agg(['mean', 'std', 'median', 'count'])
    vals.columns = ['_'.join(col) for col in vals.columns]
    return vals.join(groups.size().rename('scored')).reset_index()


def _with_counts(design, stats, keys):
    out = design.merge(stats, on=keys, how='left', validate='one_to_one')
    counts = [c for c in out if c == 'scored' or c.endswith('_count')]
    out[counts] = out[counts].fillna(0).astype(int)
    return out


def _summaries(data, native, base):
    base = pd.DataFrame([base])
    paper_keys = [*GROUP, 'method']
    budget_design = pd.DataFrame([(f, FIXED) for f in BUDGETS]+[(0., TARGET)],
                                 columns=['budget_fraction','condition'])
    design = base.merge(pd.DataFrame({'method':METHODS}),how='cross').merge(budget_design,how='cross')
    paper = _with_counts(design, _stats(data, paper_keys, METRICS), paper_keys)
    native_keys = ['cohort','model','method','epsilon','population']
    stops = pd.concat([native.assign(population='all exits'),
                       native[native.seeds_reached == 2].assign(population='both seeds reached')])
    nd = base.merge(pd.DataFrame({'method':SEARCHES}),how='cross').merge(
        pd.DataFrame({'epsilon':EPSILONS}),how='cross').merge(
        pd.DataFrame({'population':['all exits','both seeds reached']}),how='cross')
    ns = _with_counts(nd, _stats(stops, native_keys, NATIVE_METRICS), native_keys)
    return paper, ns


def _pairs(data, paper):
    """Report differences on joint successes, with the two marginal success counts."""
    ids = [*GROUP, 'case']
    records = []
    metrics = ['audit_r2','queries','nonzero','terms_per_evaluation']
    for search in ('centered','parent_centered','vin_centered'):
        left = data.loc[data.method.eq(search), [*ids,*metrics]]
        paired = data[data.method.ne(search)].merge(left,on=ids,suffixes=('','_search'),validate='many_to_one')
        dif = paired[[*GROUP,'method']].copy()
        for k in metrics:
            dif[k] = paired[k+'_search'] - paired[k]
        dif['higher_r2'] = dif.audit_r2.gt(1e-12)
        dif['fewer_queries'] = dif.queries.lt(0)
        dif['fewer_terms'] = dif.nonzero.lt(0)
        dif['fewer_terms_per_evaluation'] = dif.terms_per_evaluation.lt(-1e-12)
        dif['fewer_queries_or_terms'] = dif.fewer_queries | dif.fewer_terms
        flags = list(dif.columns[-5:])
        keys = [*GROUP,'method']
        group = dif.groupby(keys,sort=False)
        paired_stats = group[metrics].agg(['mean','std','median'])
        paired_stats.columns = [f'{k}_difference_{stat}' for k,stat in paired_stats]
        paired_stats = paired_stats.join(group[flags].sum()).join(group.size().rename('paired'))
        coverage = paper[['method','scored','updated_all_three',*GROUP]]
        denominator = coverage[coverage.method.ne(search)].rename(columns={'scored':'comparator_scored'}).merge(
            coverage.loc[coverage.method.eq(search), [*GROUP,'scored']].rename(columns={'scored':'search_scored'}),
            on=GROUP,validate='many_to_one')
        out = denominator.merge(paired_stats.reset_index(),how='left',on=keys).rename(columns={'method':'comparator'})
        out[['paired',*flags]] = out[['paired',*flags]].fillna(0).astype(int)
        records.append(out.assign(search=search))
    return pd.concat(records,ignore_index=True)


def _coverage(root, cohort):
    case_ids = {c['id'] for c in cohort.cases}
    records = []
    for record in cohort.coverage:
        cid = record['case']
        row = dict(record, cohort=cohort.name)
        if bool(record['scored_in_all_three']) != (cid in case_ids):
            raise ValueError(f'{cid}: source comparison population disagrees with frozen cohort')
        for model in PAPER_MODELS:
            base = root/cohort.name/model/'cases'/cid
            row[model+'_updated_seeds'] = (sum((base/f'seed-{s}'/'result.json').is_file() for s in (0,1))
                                           if record[model] == 'scored' else 0)
        row['updated_all_three'] = cid in case_ids and all(row[m+'_updated_seeds'] == 2 for m in PAPER_MODELS)
        records.append(row)
    result = pd.DataFrame(records)
    if (len(case_ids) != len(cohort.cases) or len(result) != cohort.planned_count or result.case.duplicated().any()
            or case_ids != set(result.loc[result.scored_in_all_three, 'case'])):
        raise ValueError(f'{cohort.name}: inconsistent source coverage')
    return result


def build_report(root, cohorts, *, output=None):
    """Report each cohort separately, using a common passage set for all three models."""
    root = Path(root)
    out = Path(output) if output is not None else root/'report'
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.report.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=out) as name:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = Path(name)
        plan = root/'plan.json'
        protocol_sha = identity(json.loads(plan.read_bytes())) if plan.is_file() else None
        summary, paired, native_summary, coverage = [], [], [], []
        counts = {}
        for label, cohort in cohorts.items():
            if label != cohort.name:
                raise ValueError('Cohort label mismatch')
            cov = _coverage(root, cohort)
            coverage.append(cov)
            complete = set(cov.loc[cov.updated_all_three,'case'])
            counts[label] = dict(panel_sha256=cohort.panel_sha256, source_planned=len(cov),
                                 source_scored_by_model={m:int(cov[m].eq('scored').sum()) for m in PAPER_MODELS},
                                 source_scored_all_three=len(cohort.cases), updated_all_three=len(complete),
                                 completed_seeds_by_model={m:int(cov[m+'_updated_seeds'].sum()) for m in PAPER_MODELS})
            base = {k:v for k,v in counts[label].items() if k in ('source_planned','source_scored_all_three','updated_all_three')}
            folder = tmp/label
            folder.mkdir()
            paper_parts = []
            with gzip.open(folder/'seed_fits.csv.gz','wt',compresslevel=2,newline='') as sf, \
                 gzip.open(folder/'passage_fits.csv.gz','wt',compresslevel=2,newline='') as pf, \
                 gzip.open(folder/'native_passages.csv.gz','wt',compresslevel=2,newline='') as nf:
                sw, pw, nw = csv.writer(sf), csv.writer(pf), csv.writer(nf)
                cols = [*META,'method','condition','budget_fraction',*METRICS]
                ncols = [*META,'method','epsilon','seeds_reached',*NATIVE_METRICS]
                sw.writerow([*META,'replicate','method','budget_fraction','budget',*METRICS])
                pw.writerow(cols)
                nw.writerow(ncols)
                for model in PAPER_MODELS:
                    rows, stops = [], []
                    for case in cohort.cases:
                        if case['id'] not in complete:
                            continue
                        location = root/label/model/'cases'/case['id']
                        seeds = [_validate(json.loads((location/f'seed-{s}'/'result.json').read_bytes()),
                                           case, cohort, model, s, protocol_sha) for s in (0,1)]
                        meta = (label, model, case['id'], case['d'], case['task'], case['span_kind'])
                        fit, nr = _passage(*zip(*seeds), meta, sw)
                        pw.writerows(fit)
                        nw.writerows(nr)
                        rows.extend(fit)
                        stops.extend(nr)
                    data = pd.DataFrame.from_records(rows, columns=cols)
                    native = pd.DataFrame.from_records(stops, columns=ncols)
                    data[METRICS] = data[METRICS].astype(float)
                    native[NATIVE_METRICS] = native[NATIVE_METRICS].astype(float)
                    paper, ns = _summaries(data, native, dict(base,cohort=label,model=model))
                    paper_parts.append(paper)
                    paired.append(_pairs(data, paper))
                    native_summary.append(ns)
            cohort_paper = pd.concat(paper_parts,ignore_index=True)
            cohort_paper.to_csv(folder/'paper.csv',index=False)
            summary.append(cohort_paper)
        for label, parts in [('paper',summary),('native',native_summary),('paired',paired),('coverage',coverage)]:
            pd.concat(parts,ignore_index=True).to_csv(tmp/(label+'.csv'),index=False)
        (tmp/'README.md').write_text(
            "# Updated deletion searches\n\n"
            "Each cohort has its own paper.csv. The top-level paper.csv stacks those tables by cohort and model. "
            "Original is the historical comparison panel. Replication is the independently drawn panel.\n\n"
            "All methods share the passages with two sealed seeds for all three models. coverage.csv also "
            "retains every planned source case and reports its source status and available replay seeds. "
            "Individual models can finish their replays before the passage enters the joint table.\n\n"
            "At a fixed budget, queries is the charged number of distinct model inputs and nonzero is the "
            "number of nonconstant nonzero terms in the method's own representation. Compute nonzero/queries "
            "within each seed, then average the two seeds. Means, medians and sample standard deviations "
            "(ddof=1) describe variation across these passage averages. *_count gives the finite passage "
            "count for each metric. Native term counts depend on the basis.\n\n"
            "At audit R² ≥ .90, select the cheapest observed passing fit for each seed separately, "
            "breaking equal query counts by the lower budget. A passage must pass in both seeds. "
            "This is a retrospective audit threshold. The scored column and updated_all_three give "
            "the numerators and denominators. In paired.csv, differences are search minus comparator; "
            "each contrast uses only passages on which both methods qualified.\n\n"
            "native.csv instead measures the searches at their own anchor-loss stopping criteria. "
            "The all-exits population includes the final available checkpoint when a threshold was "
            "missed. Both-seeds-reached includes only passages where both seeds met that threshold. "
            "fit_queries covers acquisition during the search, whereas fixed-budget queries includes "
            "charged validation. Native fit costs and fixed-budget costs have different scopes.\n"
        )
        save(tmp/'counts.json', counts)
        files = [p for p in tmp.rglob('*') if p.is_file()]
        for p in sorted(files,key=lambda p:p == tmp/'counts.json'):
            target = out/p.relative_to(tmp)
            target.parent.mkdir(parents=True,exist_ok=True)
            p.replace(target)
    return out
