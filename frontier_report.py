"""Summarize the matched local-frontier pilot from its resumable SQLite ledger."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import json
from itertools import groupby
from math import isfinite
from pathlib import Path
import sqlite3
from statistics import median

import numpy as np


CELL = ('case', 'split', 'intervention', 'table', 'anchor_n', 'seed', 'timing_mode')
METHOD = (*CELL, 'method')
TARGETS = (.90, .95, .99)
ALLOWANCES = tuple(2**i for i in range(4, 13))


def _finite(x):
    return isinstance(x, (int, float)) and isfinite(x)


def _key(row, fields):
    return tuple(row.get(k) for k in fields)


def _id(row, fields):
    return {k: row.get(k) for k in fields}


def _groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[_key(r, keys)].append(r)
    return result


def _ratio(x, y):
    return x/y if _finite(x) and _finite(y) and y > 0 else None


def _write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(',', ':')) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    temp.replace(path)


def _primary(rows):
    return [r for r in rows if r.get('variant', 'primary') == 'primary']


def _exact(row):
    return str(row['table']).lower() in {'a', 'exact', 'full', 'full_finite'}


def _sampled(row):
    return str(row['table']).lower() in {'b', 'sampled', 'budgeted'}


def paired(rows):
    """One fixed-budget pair per baseline order. Never choose by evaluation score."""
    result = []
    for batch in _groups(_primary(rows), (*CELL, 'budget')).values():
        lat = [r for r in batch if r['method'] == 'lattice']
        if len(lat) != 1:
            continue  # Missing/ambiguous lattice partners are separately visible in fits.csv.
        ours = lat[0]
        for other in batch:
            if other is ours:
                continue
            matched = _finite(ours.get('local_r2')) and _finite(other.get('local_r2'))
            c = _id(other, (*CELL, 'method', 'order', 'budget'))
            c.update(lattice_status=ours['status'], comparator_status=other['status'], paired_score=matched,
                     lattice_queries=ours.get('queries'), comparator_queries=other.get('queries'),
                     lattice_order=ours.get('order'), lattice_r2=ours.get('local_r2'),
                     comparator_r2=other.get('local_r2'))
            if matched:
                c['lattice_minus_comparator_r2'] = ours['local_r2'] - other['local_r2']
                c['query_ratio_comparator_to_lattice'] = _ratio(other.get('queries'), ours.get('queries'))
                c['term_ratio_comparator_to_lattice'] = _ratio(other.get('terms'), ours.get('terms'))
                if ours.get('timing_mode') == 'cold':
                    c['cold_time_ratio_comparator_to_lattice'] = _ratio(other.get('fit_seconds'), ours.get('fit_seconds'))
            result.append(c)
    return result


def thresholds(rows):
    """Retrospective selection uses validation only. The first chosen fit gets one audit."""
    result = []
    for group in _groups(_primary(rows), METHOD).values():
        for target in TARGETS:
            candidates = [r for r in group if _finite(r.get('val_r2')) and r['val_r2'] >= target
                          and _finite(r.get('queries'))]
            entry = _id(group[0], METHOD) | dict(target=target, observed_candidates=len(group),
                                                validation_reached=bool(candidates), audit_confirmed=False)
            if candidates:
                chosen = min(candidates, key=lambda r: (r['queries'], r.get('terms') or 0,
                                                         r.get('order') or 0, r.get('budget') or 0))
                entry.update(_id(chosen, ('order', 'budget', 'queries', 'terms', 'fit_seconds', 'val_r2',
                                          'local_r2', 'validation_queries')))
                entry['audit_confirmed'] = _finite(chosen.get('local_r2')) and chosen['local_r2'] >= target
            result.append(entry)
    return result


def threshold_pairs(rows):
    result = []
    for group in _groups(rows, (*CELL, 'target')).values():
        lat = next((r for r in group if r['method'] == 'lattice'), None)
        if lat is None:
            continue
        for other in group:
            if other is lat:
                continue
            c = _id(other, (*METHOD, 'target'))
            c.update(lattice_confirmed=lat['audit_confirmed'], comparator_confirmed=other['audit_confirmed'])
            if c['lattice_confirmed'] and c['comparator_confirmed']:
                c['lattice_fewer_queries'] = lat['queries'] < other['queries']
                c['lattice_fewer_terms'] = lat['terms'] < other['terms']
                c['comparator_within_5x_queries'] = other['queries'] <= 5*lat['queries']
                if other.get('timing_mode') == 'cold' and _finite(other.get('fit_seconds')) and _finite(lat.get('fit_seconds')):
                    c['comparator_within_5x_seconds'] = other['fit_seconds'] <= 5*lat['fit_seconds']
            result.append(c)
    return result


def _term_thresholds(fits):
    results=[]
    for group in _groups(fits,METHOD).values():
        for field in ('compression','common_compression'):
            candidates=[(v['terms'],r['queries'],r.get('order') or 0,v) for r in group if _finite(r.get('queries'))
                        for v in r.get(field,[]) if _finite(v.get('val_r2'))]
            for target in TARGETS:
                options=[c for c in candidates if c[3]['val_r2']>=target]
                chosen=min(options,key=lambda c:c[:3]) if options else None
                entry=_id(group[0],METHOD)|dict(basis=field,target=target,eligible=bool(candidates),
                                               validation_reached=bool(chosen),audit_confirmed=False)
                if chosen:
                    k,q,r,metric=chosen
                    entry.update(terms=k,queries=q,order=r,val_r2=metric['val_r2'],local_r2=metric.get('local_r2'),
                             audit_confirmed=_finite(metric.get('local_r2')) and metric['local_r2']>=target)
                results.append(entry)
    return results


def _relative_landmarks(rows, stops):
    """Show how far a comparator was actually tried, including censored fits."""
    trials = _groups(_primary(rows), CELL)
    entries = []
    for ref in stops:
        if ref['method'] != 'lattice' or not ref.get('audit_confirmed'):
            continue
        group = trials.get(_key(ref, CELL), [])
        for (method,), fits in _groups(group, ('method',)).items():
            if method == 'lattice':
                continue
            for cost in ('queries', 'fit_seconds'):
                if cost=='fit_seconds' and ref.get('timing_mode')!='cold':
                    continue
                if not _finite(ref.get(cost)) or ref[cost]<=0:
                    continue
                cap=5*ref[cost]
                attempted=[f for f in fits if _finite(f.get(cost))]
                within=[f for f in attempted if f[cost]<=cap]
                observed=[f for f in within if _finite(f.get('val_r2')) and f['val_r2']>=ref['target']]
                # Choose the least costly validation-qualified run without seeing its audit.
                chosen=min(observed, key=lambda f:(f[cost],f.get('terms') or 0,f.get('order') or 0)) if observed else {}
                entries.append(_id(ref, (*CELL, 'target')) | dict(method=method,cost=cost,limit=cap,
                     largest_observed_cost=max((f[cost] for f in attempted),default=None),
                     observed_fits_within_limit=len(within),attempted_reaches_limit=any(f[cost]>=cap for f in attempted),
                     chosen_validation_cost=chosen.get(cost),chosen_audit_r2=chosen.get('local_r2'),
                     confirmed_within_limit=_finite(chosen.get('local_r2')) and chosen['local_r2']>=ref['target']))
    return entries


def _budget_curves(rows):
    """Select fits or displayed terms using validation at a particular allowance."""
    frames = []
    for group in _groups(_primary(rows), METHOD).values():
        ident = _id(group[0], METHOD)
        fitted = [r for r in group if _finite(r.get('queries'))]
        for axis, key in [('model_inputs', None), ('native_terms', 'compression'),
                          ('common_terms', 'common_compression')]:
            candidates = []
            for row in fitted:
                if key is None:
                    candidates.append((row['queries'], row))
                else:
                    candidates.extend((c['terms'], c) for c in row.get(key, []) if c.get('terms') is not None)
            budgets = ALLOWANCES if not key else (0, 1, 2, 4, 8, *ALLOWANCES)
            for allowance in budgets:
                filtered = [(cost, r) for cost, r in candidates if cost <= allowance and _finite(r.get('val_r2'))]
                selected = max(filtered, key=lambda x: (x[1]['val_r2'], -x[0])) if filtered else None
                frames.append(ident | dict(axis=axis, allowance=allowance, chosen_cost=selected[0] if selected else None,
                                           val_r2=selected[1]['val_r2'] if selected else None,
                                           local_r2=selected[1].get('local_r2') if selected else None))
    return frames


def _coverage(rows, manifest):
    cases = {c['id']: c for c in manifest.get('cases', [])}
    conditions = {(c['case'], c['intervention']) for c in manifest.get('conditions', [])}
    observed = _groups(rows, ('case', 'intervention'))
    return [dict(case=k, intervention=condition, split=cases.get(k, {}).get('split'),
                 scheduled=(k, condition) in conditions, recorded_rows=len(observed[k, condition]),
                 rows_with_a_score=sum(_finite(r.get('local_r2')) for r in observed[k, condition]),
                 statuses=dict(Counter(r['status'] for r in observed[k, condition])))
            for k, condition in sorted(conditions | set(observed))]


def _main_table(rows):
    """Keep timing protocol, intervention, anchor count, fit order and budgets separate."""
    fields = ('split', 'intervention', 'method', 'order', 'budget', 'anchor_n', 'timing_mode')
    metrics = ('local_r2', 'val_r2', 'global_r2', 'fresh_r2', 'queries', 'terms', 'nonzero_terms',
               'fit_seconds', 'local_sse', 'local_sst')
    output = []
    for group in _groups(rows, fields).values():
        cases = _groups(group, ('case',))
        record = _id(group[0], fields) | dict(recorded_fits=len(group), recorded_passages=len(cases),
                    scored_passages=len({r['case'] for r in group if _finite(r.get('local_r2'))}),
                    statuses=dict(Counter(r['status'] for r in group)))
        for field in metrics:
            values = []
            for entries in cases.values():
                finite = [r[field] for r in entries if _finite(r.get(field))]
                if finite:
                    values.append(sum(finite)/len(finite))
            record['median_'+field] = median(values) if values else None
        output.append(record)
    return output


def _pilot_findings(dest, rows, pairs, term_pairs, coverage, out):
    """Use a fixed held-out slice including failed/incomplete target attempts."""
    def heldout(r):
        return str(r.get('split','')).lower() in {'test','eval','evaluation','heldout','final'}
    def selected(r):
        return heldout(r) and r.get('anchor_n')==8 and r.get('timing_mode')=='metered_replay' and r.get('seed')==0
    base = [r for r in _primary(rows) if selected(r)]
    paired = [r for r in pairs if selected(r) and r['target']==.95]
    n_planned = sum(c['scheduled'] for c in coverage)
    hold = [c for c in coverage if c['scheduled'] and heldout(c)]
    started = sum(c['recorded_rows']>0 for c in coverage if c['scheduled'])
    done = sum(any((out/'cases'/c['case']/c['intervention']/marker).is_file()
                   for marker in ('core.done','paper_core.done','frozen.done'))
               for c in coverage if c['scheduled'])
    lines = ['# Local reconstruction results','',
        f'{started}/{n_planned} scheduled conditions have a recorded fit. {done}/{n_planned} have a completed core or frozen condition file. '
        f'{sum(c["recorded_rows"]>0 for c in hold)}/{len(hold)} scheduled evaluation conditions have any result. '
        'A condition pairs one passage and one intervention. The core file can precede the wider budget and order sweep.','',
        'These comparisons use held-out passages, eight anchors, seed zero, and separate method-level accounting of physical inputs. '
        'Standalone GPU timings are available only in the cold rows.','', '## Does the native stopping criterion predict local fidelity?','']
    native = [r for r in base if r['method']=='lattice' and (_exact(r) or _sampled(r) and r.get('budget')==64)]
    if not native:
        lines.append('No held-out lattice fit from this predeclared slice is available yet.')
    else:
        lines += ['| Fit | Records | Native ε=.05 reached with positive anchor variance | Local R² ≥ .95 among those stops | Median local R² at those stops |',
                  '|---|---:|---:|---:|---:|']
        for (table,), group in sorted(_groups(native, ('table',)).items()):
            stopped = [r for r in group if r.get('main_epsilon_reached') and _finite(r.get('native_loss'))]
            local = [r['local_r2'] for r in stopped if _finite(r.get('local_r2'))]
            score = f'{median(local):.3f}' if local else '—'
            label = 'A · full bank' if _exact(group[0]) else 'B · 64 queries allowed'
            lines.append(f'| {label} | {len(group)} | {len(stopped)} | {sum(v>=.95 for v in local)}/{len(stopped)} | {score} |'.replace('0/0','—'))
        lines += ['', 'The native tolerance concerns the search bank. The local column measures the frozen explanation over nearby token edits.']
    lines += ['', '## Which methods reached the same local score?', '']
    if paired:
        lines += ['A fit first qualifies on validation at R² ≥ .95; its held-out audit must confirm that threshold. '
                  'Each row includes all observed matched conditions, including conditions where one or both methods missed the threshold.','',
                  '| Protocol | Comparator | Observed pairs | Lattice reached | Comparator reached | Both reached | Lattice used fewer queries | Lattice used fewer terms |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for (table,method), group in sorted(_groups(paired, ('table','method')).items()):
            both = [r for r in group if r['lattice_confirmed'] and r['comparator_confirmed']]
            line = (f"| {table} | {method} | {len(group)} | {sum(r['lattice_confirmed'] for r in group)} | "
                    f"{sum(r['comparator_confirmed'] for r in group)} | {len(both)} | "
                    f"{sum(r['lattice_fewer_queries'] for r in both)}/{len(both)} | {sum(r['lattice_fewer_terms'] for r in both)}/{len(both)} |")
            lines.append(line.replace('0/0','—'))
        lines += ['', 'Fewer-query and fewer-term counts require two confirmed scores. Ties count as zero wins. '
                  'The threshold search is retrospective. The selected fit’s query count excludes validation and alternative fits examined.']
    else:
        lines.append('No matched held-out condition has a recorded lattice and comparator attempt yet.')
    sparsity = [r for r in term_pairs if selected(r) and r['target']==.95]
    if sparsity:
        lines += ['', '## How many displayed interactions suffice?', '',
                  'For each method, select its smallest tested term count that reaches .95 on validation, then check it on the local audit. '
                  'This differs from counting all terms of the cheapest fit. The common basis permits direct comparison on complete games.',
                  '', '| Protocol | Basis | Comparator | Observed eligible pairs | Both confirmed | Lattice used fewer displayed terms |',
                  '|---|---|---|---:|---:|---:|']
        for (table,basis,method), group in sorted(_groups(sparsity, ('table','basis','method')).items()):
            both=[r for r in group if r['lattice_confirmed'] and r['comparator_confirmed']]
            lines.append(f"| {table} | {'native' if basis=='compression' else 'common'} | {method} | {len(group)} | "
                         f"{len(both)} | {sum(r['lattice_fewer_terms'] for r in both)} |" )
    lines += ['', 'Table A uses full finite calculations. Exact k-SII is the common KernelSHAP-IQ and SVARM-IQ reference. '
              'A full-data ProxySHAP tree is a surrogate. Table B measures sampled fits at finite budgets. '
              'Consult the coverage tables for unobserved, censored and numerically undefined cells. An untried order cannot establish a lattice advantage.','']
    path = dest/'RESULTS.md'
    temp = path.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines))
    temp.replace(path)


def _curve_summary(points):
    # First average available seeds/interventions within each passage. One passage,
    # one vote in the median. Never mix dev/final, timing modes or anchor counts.
    fields = ('split', 'table', 'timing_mode', 'anchor_n', 'method', 'axis', 'allowance')
    summary = []
    for group in _groups(points, fields).values():
        per_case = []
        for case in _groups(group, ('case',)).values():
            items = [r['local_r2'] for r in case if _finite(r.get('local_r2'))]
            if items:
                per_case.append(sum(items)/len(items))
        ci = [None, None]
        if len(per_case) >= 2:
            samples = np.random.default_rng(20261211).choice(per_case, (1000, len(per_case)))
            ci = np.quantile(np.median(samples, axis=1), [.025, .975]).tolist()
        summary.append(_id(group[0], fields) | dict(median_case_r2=median(per_case) if per_case else None,
                        ci_025=ci[0],ci_975=ci[1],
                        scored_passages=len(per_case), observed_passages=len({r['case'] for r in group}),
                        scored_condition_seeds=sum(_finite(r.get('local_r2')) for r in group),
                        observed_condition_seeds=len(group)))
    return summary


def _plots(dest, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Draw independent panels; exact and sampled answers use different allowances.
    for axis, filename, xlabel in [('model_inputs', 'local_fidelity_by_evaluations', 'Distinct model inputs'),
                                   ('native_terms', 'local_fidelity_by_terms', 'Displayed interactions'),
                                   ('common_terms', 'local_fidelity_by_common_terms', 'Displayed product-basis interactions')]:
        pool = [r for r in summary if r['axis'] == axis and r['anchor_n'] == 8 and
                str(r['split']).lower() in {'test', 'eval', 'evaluation', 'heldout', 'final'} and
                r['median_case_r2'] is not None]
        panels = _groups(pool, ('table', 'timing_mode', 'split'))
        if not panels:
            continue
        fig, axes = plt.subplots(1, len(panels), figsize=(5*len(panels), 3.8), squeeze=False,
                                 layout='constrained')
        for ax, ((table, mode, split), part) in zip(axes.flat, sorted(panels.items())):
            for (method,), values in sorted(_groups(part, ('method',)).items()):
                values.sort(key=lambda r:r['allowance'])
                ax.plot([v['allowance'] for v in values], [v['median_case_r2'] for v in values],
                        marker='o', ms=3, label=method)
                ci = [v for v in values if v['ci_025'] is not None]
                if ci:
                    ax.fill_between([v['allowance'] for v in ci], [v['ci_025'] for v in ci],
                                    [v['ci_975'] for v in ci], alpha=.08)
            ax.axhline(.95, color='gray', ls=':', lw=1)
            ax.set(title=f'{table} · {mode}', xlabel=xlabel, ylabel='Median passage local R²')
            ax.set_xscale('symlog', base=2, linthresh=1)
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=7)
        img = dest/f'{filename}.png'
        tmp = img.with_suffix('.png.tmp')
        fig.savefig(tmp, format='png', dpi=150)
        tmp.replace(img)
        plt.close(fig)


def _read_ledger(out, dest):
    """Stream full records once; keep at most one passage's compression arrays in RAM."""
    small, points, term_stops = [], [], []
    with sqlite3.connect(f'{(out / "results.sqlite").resolve().as_uri()}?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        fields = [k for k, in db.execute('SELECT DISTINCT j.key FROM fits, json_each(fits.payload) AS j')]
        query = db.execute("SELECT payload FROM fits ORDER BY json_extract(payload,'$.case'), rowid")
        with ExitStack() as stack:
            writers = {}
            for name in ('fits','exact','sampled','attribution'):
                handle = stack.enter_context((dest/(name+'.csv.tmp')).open('w',newline='',encoding='utf8'))
                writer = writers[name] = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
            for _, case in groupby((json.loads(v) for v, in query), key=lambda r:r['case']):
                fits = []
                for row in case:
                    formatted = {k: json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v
                                 for k,v in row.items()}
                    writers['fits'].writerow(formatted)
                    if row.get('variant', 'primary')=='primary':
                        table = ('exact' if _exact(row) else 'sampled' if _sampled(row)
                                 else 'attribution' if row['table']=='attribution' else None)
                        if table:
                            writers[table].writerow(formatted)
                        if table in ('exact','sampled'):
                            fits.append({k:row[k] for k in (*METHOD, 'variant','queries','order','budget','val_r2',
                                'local_r2','compression','common_compression') if k in row})
                    small.append({k:v for k,v in row.items() if not isinstance(v,(dict,list))})
                points.extend(_budget_curves(fits))
                term_stops.extend(_term_thresholds(fits))
    for name in writers:
        (dest/(name+'.csv.tmp')).replace(dest/(name+'.csv'))
    return small, points, term_stops


def build_report(out: Path):
    """Publish one coherent report at a time, including manual mid-run refreshes."""
    out = Path(out)
    with (out/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_report(out)


def _build_report(out):
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    dest = out/'report'
    dest.mkdir(exist_ok=True)
    rows, points, term_stops = _read_ledger(out, dest)
    exact = [r for r in _primary(rows) if _exact(r)]
    sampled = [r for r in _primary(rows) if _sampled(r)]
    _write(dest/'table_A_summary.csv', _main_table(exact))
    _write(dest/'table_B_summary.csv', _main_table(sampled))
    coverage = _coverage(rows, manifest)
    _write(dest/'condition_coverage.csv', coverage)
    reconstruction = [r for r in rows if _exact(r) or _sampled(r)]
    matches = paired(reconstruction)
    _write(dest/'paired_at_same_budget.csv', matches)
    stops = thresholds(reconstruction)
    _write(dest/'validation_selected_thresholds.csv', stops)
    comparisons = threshold_pairs(stops)
    term_comparisons=[]
    for (basis,), eligible in _groups([r for r in term_stops if r['eligible']],('basis',)).items():
        term_comparisons.extend(r|dict(basis=basis) for r in threshold_pairs(eligible))
    _write(dest/'minimum_displayed_terms.csv',term_stops)
    _write(dest/'paired_minimum_displayed_terms.csv',term_comparisons)
    _pilot_findings(dest, rows, comparisons, term_comparisons, coverage, out)
    _write(dest/'paired_at_same_threshold.csv', comparisons)
    _write(dest/'five_times_lattice_coverage.csv', _relative_landmarks(reconstruction, stops))
    summary = []
    fields = ('split', 'intervention', 'table', 'anchor_n', 'timing_mode', 'method', 'target')
    for group in _groups(comparisons, fields).values():
        both = [r for r in group if r['lattice_confirmed'] and r['comparator_confirmed']]
        summary.append(_id(group[0], fields) | dict(paired_condition_seeds=len(group),
            paired_passages=len({r['case'] for r in group}), both_reached=len(both),
            lattice_reached=sum(r['lattice_confirmed'] for r in group),
            comparator_reached=sum(r['comparator_confirmed'] for r in group),
            lattice_query_wins=sum(r['lattice_fewer_queries'] for r in both),
            lattice_term_wins=sum(r['lattice_fewer_terms'] for r in both)))
    _write(dest/'threshold_win_counts.csv', summary)
    _write(dest/'frontiers_by_condition.csv', points)
    curves = _curve_summary(points)
    _write(dest/'frontier_summary.csv', curves)
    _plots(dest, curves)
    counts = dict(recorded_rows=len(rows), statuses=dict(Counter(r['status'] for r in rows)),
                  planned_conditions=len(manifest.get('conditions', [])),
                  observed_conditions=len({_key(r, ('case','intervention')) for r in rows}))
    counts_temp = dest/'counts.json.tmp'
    counts_temp.write_text(json.dumps(counts, indent=2)+'\n')
    counts_temp.replace(dest/'counts.json')
    about = dest/'README.md.tmp'
    about.write_text('''# Local token reconstruction

Start with [the matched results](RESULTS.md) for the published .05 lattice stop and coverage. The paper run also reports validation-selected lattice tolerances in paper_tuned_targets.csv, paper_tuned_displayed_terms.csv and paper_tuned_frontiers.csv. exact.csv and sampled.csv contain individual primary fits. fits.csv includes every sensitivity, order slice, numerical failure and partial fit. condition_coverage.csv distinguishes observed from planned conditions; threshold_win_counts.csv gives paired denominators. Each record applies to a single prompt. Keep development cases separate from evaluation cases.

The local score is one minus squared vector error divided by neighborhood response variance under independent 80% retention. A missing relative score means no measurable variance or no usable predictor. Inspect local_sse, local_sst and status individually. Native epsilon applies to the lattice search anchors. The exact small-game table can reuse the finite cube for scoring; it measures finite-game fidelity. The old global and fresh-donor scores are supplementary.

For budget curves we select among recorded orders and budgets by validation R² under the allowance and then report the frozen predictor’s audit R². For term curves we apply the same rule to the recorded compression budgets. The native and common-product-basis curves distinguish sparsity of the returned representation from sparsity after changing basis. The term curve has no query cap. Colors represent methods. The median gives each observed passage one vote after averaging available seeds and interventions. The available passage count can change at different budgets; inspect frontier_summary.csv and the fixed-condition pairs before comparing methods.

For each target, validation_selected_thresholds.csv selects the first qualifying fit by physical queries, then fewer terms and lower order. audit_confirmed reports whether its evaluation score reached the same target. This is a retrospective design comparison. Searching over multiple standalone fits and paying for validation can cost more than the chosen fit’s queries. The field validation_queries reports audit work when available. Model costs count distinct model inputs, with one response vector per input. The cold timing mode measures live work; metered replay wall time measures replay/solver work only. A 5× comparison is defined only for two successful fits at the same target, and time ratios require cold timings.

Use the per-case rows, completion counts and paired results together. A failed or unobserved fit is not a fidelity loss or a lattice win. Runtime forecasts for a DEEL GPU require timing on that hardware.
''')
    about.replace(dest/'README.md')
    return counts
