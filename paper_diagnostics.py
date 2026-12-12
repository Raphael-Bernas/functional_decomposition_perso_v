"""Re-score paid lattice prefixes and compare attained order on the same local game.

Only saved numerical responses and fits are used. The selection rules can read
validation R², but the audit R² is opened only after the fit has been chosen.
"""
import csv
import fcntl
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from frontier_analysis import Audits, loss, product_transform
from frontier_methods import _decode_cube, _product_design
from frontier_report import ALLOWANCES, CELL, TARGETS
from frontier_store import atomic, identity, save

POLICY_KEYS = (*CELL, 'method', 'order', 'budget', 'queries', 'terms', 'fit_seconds',
               'validation_queries', 'status', 'val_r2', 'local_r2', 'basis', 'd')


def choose(rows, target, *, cost='queries', limit=float('inf'), order_first=False):
    """Choose one fit without seeing the audience's audit score."""
    candidates = [r for r in rows if r.get('status') == 'ok' and r.get('val_r2') is not None
                  and r['val_r2'] >= target and r.get(cost) is not None and r[cost] <= limit]
    def rank(r):
        first = (r.get('order') or 0,) if order_first else ()
        return (*first, r[cost], r.get('terms') or 0, r.get('order') or 0,
                r.get('budget') or 0, -(r.get('epsilon') or 0))
    return min(candidates, key=rank, default=None)


def mobius(cube):
    coeff = np.array(cube, dtype=float, copy=True)
    for i in range((len(coeff)-1).bit_length()):
        block = coeff.reshape(-1, 2, 1 << i, coeff.shape[1])
        block[:, 1] -= block[:, 0]
    return coeff


def compression_scores(auditor, support, coeff, kind):
    select = auditor.sel[:, None]
    design = ((select & support) == support if kind == 'subset'
              else _product_design(auditor.sel,support,.8))
    return auditor._compression(support, coeff, design, kind)


def paid_prefixes(folder, rows, audit, with_compression=False):
    """Yield the reachable natural tolerance stops in this specific search, paid to this point."""
    d = rows[0]['d']
    complete = bool(audit['complete'])
    mask = audit['m_local']
    weights = None
    if complete:
        degree = np.fromiter((int(s).bit_count() for s in mask), int)
        weights = .8**degree * .2**(d-degree)
    if with_compression:
        labels = ('local','validation')
        auditor = Audits(d, {k:audit['m_'+k] for k in labels}, {k:audit['y_'+k] for k in labels}, weights)
    reference = mobius(audit['y_local']) if complete else None
    for row in rows:
        if row['method'] != 'lattice' or row['status'] != 'ok':
            continue
        file = folder/'fits'/row['file']
        metadata = json.loads(file.with_name(file.name+'-search.json').read_text())
        stops = metadata['threshold_stops']
        with np.load(file.with_suffix('.npz')) as fit:
            support, coef = fit['support'], fit['coefficients']
        if reference is not None and row['anchor_n'] == 8 and row['table'] == 'A':
            if not np.array_equal(mask, np.arange(len(mask))):
                raise ValueError('Complete truth masks are out of binary order')
            error = float(np.max(np.abs(coef-reference[support])))
            yield 'check', dict(_id(row), support_checked=len(support), max_abs_error=error)
        # Reuse known results when several tolerances return the same dictionary.
        scores = {row['terms']+1: (row['val_r2'], row['local_r2'])}
        curves = {}
        for tol, stop in stops.items():
            n = stop['paid_count']
            if not 0 < n <= len(support):
                raise ValueError('Archived stopping point has no matching paid coefficient prefix')
            if n not in scores:
                cube = _decode_cube(d, support[:n], coef[:n], 'subset', .8)
                scores[n] = (loss(audit['y_validation'], cube[audit['m_validation']])['r2'],
                             loss(audit['y_local'], cube[mask], weights)['r2'])
            val, local = scores[n]
            candidate = dict(row, epsilon=float(tol), queries=stop['cost']['queries'],
               order=max(int(m).bit_count() for m in support[:n]), terms=n-1, val_r2=val,
               local_r2=local, fit_seconds=None, search_elapsed_seconds=stop['elapsed_seconds'])
            if with_compression and n != row['terms']+1:
                if n not in curves:
                    c = {'native':compression_scores(auditor,support[:n],coef[:n],'subset')}
                    if complete:
                        cube = _decode_cube(d, support[:n], coef[:n], 'subset', .8)
                        c['common'] = compression_scores(auditor, np.arange(len(cube)), product_transform(cube,d),'product')
                    curves[n] = c
                candidate['curves'] = curves[n]
            yield 'stop', candidate


def _id(row):
    return {k: row[k] for k in (*CELL, 'budget', 'order')}


def _anchors(folder, rows, audit):
    """Same binary anchor selectors for all complete deterministic intervention fits."""
    data = json.loads((folder/'intervention.json').read_text())
    flag = np.asarray(data['anchors'])[:, data['positions']] >= 0
    masks = flag @ (1 << np.arange(flag.shape[1]))
    for r in rows:
        if r['table'] != 'A' or r['status'] != 'ok' or r['anchor_n'] != len(masks):
            continue
        with np.load(folder/'fits'/(r['file']+'.npz')) as f:
            s, c = f['support'], f['coefficients']
        if r['method'] == 'lattice':
            n = r['terms']+1
            s, c = s[:n], c[:n]
        cube = _decode_cube(r['d'], s, c, r['basis'], .8)
        entry = dict(_id(r), method=r['method'], queries=r['queries'],
                     frozen_anchor_r2=loss(audit['y_local'][masks], cube[masks])['r2'],
                     local_r2=r['local_r2'])
        yield entry


def _write(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row if k not in ('file','curves')))
    def write(f):
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    atomic(path, write, 'w')


def scheduled_coverage(plan, completed):
    """Include scheduled jobs even if the global deadline preceded their first fit."""
    groups = defaultdict(Counter)
    for c in plan['conditions']:
        for job in plan['jobs'][c['case']+'--'+c['intervention']]:
            cell = (c['target_d'], c['intervention'], job['method'], job['table'], job['order'],
                    job['budget'], job['anchor_n'], job['seed'], job['variant'], job['timing_mode'])
            count = groups[cell]
            count['scheduled'] += 1
            result = completed.get(identity((c['case'], c['intervention'], job)))
            if result is None:
                count['no_committed_result'] += 1
            else:
                count['committed'] += 1
                count['status_'+result] += 1
    fields = ('target_d','intervention','method','table','requested_order','budget','anchor_n','seed','variant','timing_mode')
    return [dict(zip(fields,group), **n) for group,n in groups.items()]


def paired_summary(targets):
    """Matched-passage target reach; Q and dictionary size require two confirmed fits."""
    cells = defaultdict(dict)
    for r in targets:
        if r['timing_mode']=='metered_replay' and r['seed']==0 and r['anchor_n']==8:
            cells[r['table'],r['target'],r['case'],r['intervention']][r['method']] = r
    groups = defaultdict(list)
    for (table,target,case,law),methods in cells.items():
        if 'lattice' not in methods:
            continue
        for method,other in methods.items():
            if method == 'lattice':
                continue
            for panel in ('all',) if law in ('all_uniform','all_zipf') else ('all','main'):
                groups[table,target,method,panel].append((case, methods['lattice'], other))
    for (table,target,method,panel),pairs in sorted(groups.items()):
        by_passage = defaultdict(list)
        joint=[]
        for case,a,b in pairs:
            by_passage[case].append(int(a['audit_confirmed'])-int(b['audit_confirmed']))
            if a['audit_confirmed'] and b['audit_confirmed']:
                joint.append((a,b))
        values = np.asarray([np.mean(by_passage[c]) for c in sorted(by_passage)])
        bounds = (None,None)
        if len(values)>1:
            rng = np.random.default_rng(20261211)
            samples = rng.choice(values,(5000,len(values)),replace=True).mean(axis=1)
            bounds = np.quantile(samples,[.025,.975])
        entry = dict(table=table,target=target,method=method,panel=panel,paired_games=len(pairs),
                     passages=len(values),lattice_confirmed=sum(a['audit_confirmed'] for _,a,_ in pairs),
                     other_confirmed=sum(b['audit_confirmed'] for _,_,b in pairs),joint=len(joint),
                     passage_mean_reach_difference=values.mean(),ci025=bounds[0],ci975=bounds[1])
        for field in ('queries','terms'):
            entry['lattice_fewer_'+field] = sum(a[field]<b[field] for a,b in joint)
            entry['ties_'+field] = sum(a[field]==b[field] for a,b in joint)
            ratio = [a[field]/b[field] for a,b in joint if b[field]>0]
            entry['median_ratio_'+field] = np.median(ratio) if ratio else None
        yield entry


def report(out):
    """Summarize evaluation passages, with a separate row for every bank size and seed."""
    out = Path(out)
    dest = out/'report'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'.paper-diagnostics.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _report(out, dest)


def _report(out, dest):
    if not (out/'results.sqlite').is_file():
        raise FileNotFoundError(out/'results.sqlite')
    by_game = defaultdict(list)
    completed = {}
    with sqlite3.connect(f"file:{out.resolve()}/results.sqlite?mode=ro", uri=True) as db:
        for key, raw in db.execute("select key,payload from fits where key like '%.0'"):
            data = json.loads(raw)
            completed[key[:-2]] = data['status']
            if data['split'] != 'evaluation' or data['variant'] != 'primary' or data['table'] not in ('A','B'):
                continue
            row = {k: data.get(k) for k in POLICY_KEYS}
            row.update(file=key[:-2], epsilon=.05 if data.get('main_epsilon_reached') else None)
            row['curves'] = {basis:data[field] for basis,field in [('native','compression'),('common','common_compression')]
                             if field in data}
            by_game[data['case'],data['intervention']].append(row)
    stopped, targets, matches, checked, anchors, displayed, frontier = [], [], [], [], [], [], []
    for (case, law), rows in by_game.items():
        folder = out/'cases'/case/law
        with np.load(folder/'truth.npz') as data:
            audit = {k: data[k] for k in ('m_local','y_local','m_validation','y_validation','complete')}
        additions = []
        default = {r['file']:r for r in rows if r['method'] == 'lattice'}
        for kind, r in paid_prefixes(folder, rows, audit, with_compression=True):
            if kind == 'check':
                checked.append(r)
            else:
                stopped.append({k:v for k,v in r.items() if k != 'curves'})
                primary = default[r['file']]
                if (r['epsilon'], r['queries'], r['terms']) != (primary['epsilon'], primary['queries'], primary['terms']):
                    additions.append(r)
        if bool(audit['complete']) and law in ('deletion','attention'):
            anchors.extend(_anchors(folder, rows, audit))
        cells = defaultdict(lambda: defaultdict(list))
        for r in [*rows,*additions]:
            cells[tuple(r[k] for k in CELL)][r['method']].append(r)
        for group, methods in cells.items():
            meta = dict(zip(CELL,group))
            for target in TARGETS:
                for method, candidates in methods.items():
                    selected = choose(candidates, target)
                    result = dict(meta, method=method, target=target, validated=bool(selected),
                                  audit_confirmed=False)
                    if selected:
                        result.update({k:selected[k] for k in ('queries','order','terms','budget','epsilon','val_r2','local_r2','validation_queries')})
                        result['audit_confirmed'] = selected['local_r2'] is not None and selected['local_r2'] >= target
                    targets.append(result)
                    for basis in ('native','common'):
                        options = [(point['terms'],r['queries'],r.get('order') or 0,r.get('budget') or 0,point)
                                   for r in candidates for point in r.get('curves',{}).get(basis,[])
                                   if point.get('val_r2') is not None and point['val_r2'] >= target]
                        entry = dict(meta, method=method,basis=basis,target=target,validated=bool(options),audit_confirmed=False)
                        if options:
                            k,q,degree,budget,point = min(options,key=lambda e:e[:4])
                            entry.update(displayed_terms=k,queries=q,order=degree,budget=budget or None,
                                val_r2=point['val_r2'],local_r2=point['local_r2'],
                                audit_confirmed=point['local_r2'] is not None and point['local_r2']>=target)
                        if basis == 'native' or bool(audit['complete']):
                            displayed.append(entry)
            for method,candidates in methods.items():
                for axis in ('queries','terms'):
                    for cap in ALLOWANCES if axis == 'queries' else (1,2,4,8,*ALLOWANCES):
                        options = [r for r in candidates if r.get('val_r2') is not None and r[axis] <= cap]
                        if not options:
                            continue
                        fit = min(options,key=lambda r:(-r['val_r2'],r['queries'],r['terms'],r.get('order') or 0))
                        frontier.append(dict(meta,method=method,axis=axis,cap=cap,**{k:fit[k] for k in
                            ('queries','terms','order','budget','epsilon','val_r2','local_r2')}))
            for lat in methods.get('lattice', ()):
                if lat.get('val_r2') is None or lat.get('local_r2') is None:
                    continue
                for cost in ('queries','fit_seconds'):
                    if cost == 'fit_seconds' and (lat['timing_mode'] != 'cold' or lat[cost] is None):
                        continue
                    for method, candidates in methods.items():
                        if method == 'lattice':
                            continue
                        # Asked order can differ; bank, seed, passage, game and measurement protocol cannot.
                        cap = 5*lat[cost]
                        sel = choose(candidates, lat['val_r2'], cost=cost, limit=cap, order_first=True)
                        matches.append(dict(meta, method=method, cost=cost, limit=cap, lattice_budget=lat['budget'],
                            lattice_epsilon=lat['epsilon'], lattice_cost=lat[cost], lattice_terms=lat['terms'],
                            lattice_val=lat['val_r2'], lattice_audit=lat['local_r2'],
                            max_attempted_order=max((r['order'] or 0 for r in candidates),default=None),
                            selected_order=sel['order'] if sel else None, selected_cost=sel[cost] if sel else None,
                            comparator_audit=sel['local_r2'] if sel else None, validated=sel is not None,
                            audit_matched=bool(sel and sel['local_r2'] is not None and sel['local_r2'] >= lat['local_r2'])))
    for name, entries in [('epsilon_stops',stopped),('tuned_targets',targets),('orders_to_match',matches),
                          ('exact_coefficient_checks',checked),('direct_anchor_scores',anchors),
                          ('tuned_displayed_terms',displayed),('tuned_frontiers',frontier),
                          ('tuned_pairs',list(paired_summary(targets)))]:
        _write(dest/f'paper_{name}.csv',entries)
    plan_path = out.parents[1]/'design'/'paper_plan.json'
    if plan_path.is_file():
        from frontier_freeze import checked
        plan = checked(plan_path)
        if json.loads((out/'manifest.json').read_text()).get('frozen_sha256') != plan['sha256']:
            raise ValueError('Run manifest and shared paper schedule differ')
        _write(dest/'paper_scheduled_coverage.csv', scheduled_coverage(plan,completed))
    counts = defaultdict(Counter)
    for r in targets:
        if r['target'] == .95 and r['seed'] == 0 and r['anchor_n'] == 8 and r['timing_mode'] == 'metered_replay':
            group = counts[r['table']+'/'+r['method']]
            group['conditions'] += 1
            group['confirmed'] += int(r['audit_confirmed'])
    summary = dict(tuned_95=counts, complete_lattice_checks=len(checked),
                   max_abs_coefficient_error=max((r['max_abs_error'] for r in checked), default=None))
    save(dest/'paper_diagnostics.json',summary)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    print(json.dumps(report(parser.parse_args().run_directory), indent=2))
