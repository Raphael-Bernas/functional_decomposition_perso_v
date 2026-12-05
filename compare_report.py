"""Summarize paired method-comparison checkpoints and draw local explanations."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from hashlib import sha256
from itertools import groupby, zip_longest
import json
from pathlib import Path
import tempfile
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


METHODS = {
    'lattice': ('Lattice', 'L', '#356594'),
    'shapiq_fsii': ('F-SII', 'F', '#bd6833'),
    'shapiq_ksii': ('k-SII', 'K', '#39856a'),
    'sobol': ('Sobol', 'S', '#855e9a'),
    'shapiq_fsii_sampled': ('Sampled F-SII', 'A', '#a84864'),
    'shapiq_kernel': ('KernelSHAP-IQ', 'R', '#93581e'),
    'shapiq_svarm': ('SVARM-IQ', 'V', '#3853a0'),
}
CORE = tuple(METHODS)[:4]
SAMPLED = ('shapiq_fsii', 'shapiq_fsii_sampled')
SAMPLED_KSII = ('shapiq_ksii', 'shapiq_kernel', 'shapiq_svarm')
ORIGINAL_FIVE = (*CORE, 'shapiq_fsii_sampled')
PANELS = {'main': CORE, 'sampled': SAMPLED, 'all_five': ORIGINAL_FIVE,
          'sampled_ksii': SAMPLED_KSII, 'all_reconstructors': tuple(METHODS)}
# Each entry is (checkpoint field path, scaling for display, standalone timing).
METRICS = {
    'fresh_tv_pct': (('fresh_scores', 'total_variation'), 100, False),
    'fresh_r2': (('fresh_scores', 'r2'), 1, False),
    'fresh_within_recipient_r2': (('fresh_scores', 'within_recipient_r2'), 1, False),
    'fresh_rmse': (('fresh_scores', 'rmse'), 1, False),
    'fresh_top5_overlap_pct': (('fresh_scores', 'top5_overlap'), 100, False),
    'fresh_mae': (('fresh_scores', 'mae'), 1, False),
    'fresh_weighted_rmse': (('fresh_scores', 'shapley_weighted_rmse'), 1, False),
    'fresh_winner_agreement_pct': (('fresh_scores', 'winner_agreement'), 100, False),
    'fresh_hellinger': (('fresh_scores', 'hellinger'), 1, False),
    'fresh_js_nats': (('fresh_scores', 'js_divergence_nats'), 1, False),
    'same_bank_r2': (('scores', 'r2'), 1, False),
    'same_bank_within_recipient_r2': (('scores', 'within_recipient_r2'), 1, False),
    'same_bank_rmse': (('scores', 'rmse'), 1, False),
    'same_bank_tv_pct': (('scores', 'total_variation'), 100, False),
    'endpoint_tv_pct': (('endpoint_scores', 'total_variation'), 100, False),
    'edited_row_model_endpoint_r2': (('endpoint_scores', 'r2'), 1, False),
    'runtime_s': (('runtime_seconds',), 1, True),
    'setup_s': (('setup_seconds',), 1, True),
    'runtime_with_setup_s': (('runtime_with_setup',), 1, True),
    'strongest_removal_pp': (('strongest_removal',), 100, False),
    'same_size_removal_pp': (('mean_matched_size_removal',), 100, False),
    'excess_removal_pp': (('excess_removal',), 100, False),
    'local_contrast_error_pp': (('strongest_contrast_abs_error',), 100, False),
    'local_contrast_sign_agreement_pct': (('strongest_contrast_sign_agreement',), 100, False),
    'model_s': (('model_seconds',), 1, True),
    'fit_s': (('fit_seconds',), 1, True),
    'prediction_s': (('predict_seconds',), 1, True),
    'model_rows': (('model_rows',), 1, True),
    'model_batches': (('model_batches',), 1, True),
    'unique_model_inputs': (('unique_inputs',), 1, False),
    'queried_coalitions': (('coalitions_requested',), 1, False),
    'term_count': (('terms_count',), 1, False),
    'index_rmse': (('index_rmse',), 1, False),
    'index_mae': (('index_mae',), 1, False),
}
LAW_ORDER = ('coherent', 'mask', 'uniform', 'zipf')
GROUP_ORDER = ('position', 'syntax', 'agreed', 'frequency', 'word', 'token_id',
               'frequency_fixed', 'frequency_only', 'syntax_fixed', 'function_only',
               'word_type', 'agreed_potential', 'agreed_adjacent', 'agreed_semantic',
               'random_matched', 'adaptive_rebuild')
GROUP_COLORS = ('#d4e5f4', '#fae0bf', '#ccead9', '#ecdaee', '#f3d9d3',
                '#cde6e7', '#e9e5bc', '#dbdcf0', '#e8d7c6')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def finite(x):
    return isinstance(x, (float, int)) and np.isfinite(x)


def matched_values(job, order, methods, metric):
    path, scale, standalone = METRICS[metric]
    if standalone and job['timing_mode'] != 'standalone':
        return None
    values = []
    for method in methods:
        value = job['index'].get((method, order), {})
        for key in path:
            value = (value or {}).get(key)
        if not finite(value):
            return None
        values.append(float(value) * scale)
    return values


def summaries(jobs):
    samples = defaultdict(list)
    prompts = defaultdict(set)
    for job in jobs:
        orders = sorted({k for _, k in job['index']})
        for scope, methods in PANELS.items():
            for metric in METRICS:
                matched = {k:v for k in orders if (v := matched_values(job,k,methods,metric)) is not None}
                keys = [('all', 'all'), ('law', job['law']), ('group', job['grouping']),
                        ('task', job['task']), ('law_group', (job['law'], job['grouping'])),
                        ('intact_answer', job['correct'])]
                if all(k in matched for k in range(1,6)):
                    keys.append(('fixed_cohort','orders_1_to_5'))
                for order, values in matched.items():
                    for split, level in keys:
                        key = scope, split, level, order, metric
                        samples[key].append(values)
                        prompts[key].add(job['case_id'])
    result = {}
    for key, values in samples.items():
        array = np.asarray(values)
        names = PANELS[key[0]]
        ref = array[:, 0]
        stats = {}
        for j, name in enumerate(names):
            v = array[:, j]
            stats[name] = dict(n=len(v), prompts=len(prompts[key]), median=float(np.median(v)),
                               paired_delta=float(np.median(v - ref)))
            if key[-1] in ('runtime_s','runtime_with_setup_s') and np.all(ref > 0):
                stats[name]['paired_ratio'] = float(np.median(v / ref))
        result[key] = stats
    return result


def write_csv(path, stats):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['panel', 'split', 'level', 'law', 'grouping', 'order', 'metric',
                         'method', 'matched_conditions', 'matched_prompts', 'median', 'median_paired_difference',
                         'median_paired_runtime_ratio', 'reference_method'])
        for (panel, split, level, order, metric), data in sorted(stats.items()):
            law, group = level if split == 'law_group' else ('', '')
            for name, result in data.items():
                writer.writerow([panel, split, '' if split == 'law_group' else level, law, group,
                                 order, metric, name, result['n'], result['prompts'], result['median'], result['paired_delta'],
                                 result.get('paired_ratio', ''), PANELS[panel][0]])


def prompt_uncertainty(jobs, resamples=4000, seed=917726):
    """Pool within-prompt paired contrasts and resample prompts within task."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(lambda: defaultdict(list))
    labels = {'fresh_tv_pct':'fresh_tv_difference_pp', 'runtime_s':'standalone_geometric_runtime_ratio',
              'same_bank_r2':'same_bank_r2_difference', 'fresh_r2':'fresh_r2_difference'}
    for job in jobs:
        for method, order in job['index']:
            if method == 'lattice':
                continue
            for metric in labels:
                values = matched_values(job, order, ('lattice', method), metric)
                if values is None:
                    continue
                baseline, value = values
                if metric == 'runtime_s':
                    if min(values) <= 0:
                        continue
                    contrast = np.log(value / baseline)
                else:
                    contrast = value - baseline
                groups[order, method, metric][job['task'], job['case_id']].append(contrast)
    for (order, method, metric), prompts in sorted(groups.items()):
        by_task = defaultdict(list)
        for (task, _), conditions in sorted(prompts.items()):
            by_task[task].append(np.mean(conditions))
        mean = sum(np.sum(v) for v in by_task.values()) / len(prompts)
        is_ratio = metric == 'runtime_s'
        row = dict(order=order, method=method, reference='lattice',
                   metric=labels[metric],
                   estimate=float(np.exp(mean) if is_ratio else mean),
                   matched_prompts=len(prompts), matched_conditions=sum(map(len,prompts.values())),
                   prompts_by_task=json.dumps({t:len(v) for t,v in by_task.items()},sort_keys=True),
                   ci95_low=None, ci95_high=None, bootstrap_draws=0, bootstrap_seed=seed,
                   interval_status='fewer_than_two_prompts_in_a_benchmark')
        if all(len(v) >= 2 for v in by_task.values()):
            draws = np.zeros(resamples)
            for values in by_task.values():
                draws += rng.choice(values, size=(resamples,len(values)),replace=True).sum(axis=1)
            low, high = np.quantile(draws/len(prompts), [.025,.975])
            row.update(ci95_low=float(np.exp(low) if is_ratio else low),
                       ci95_high=float(np.exp(high) if is_ratio else high),
                       bootstrap_draws=resamples,interval_status='prompt_bootstrap')
        yield row


def runtime_targets(jobs, metric='fresh_tv_pct'):
    """Compare setup-inclusive time at a prespecified fresh-donor fidelity threshold."""
    if metric not in ('fresh_tv_pct','fresh_r2'):
        raise ValueError(f'Unsupported runtime target {metric}')
    measure_r2 = metric == 'fresh_r2'
    groups = defaultdict(list)
    for job in jobs:
        for panel, methods in PANELS.items():
            for order in sorted({k for _,k in job['index']}):
                scores = matched_values(job, order, methods, metric)
                elapsed = matched_values(job, order, methods, 'runtime_with_setup_s')
                if scores is None or elapsed is None:
                    continue
                for law, grouping in (('all','all'), (job['law'],job['grouping'])):
                    groups[panel,order,law,grouping].append((job['case_id'],scores,elapsed))
    for (panel,order,law,grouping), samples in sorted(groups.items()):
        ids, scores, times = zip(*samples)
        scores, times = np.asarray(scores),np.asarray(times)
        medians = np.median(times,axis=0)
        threshold_key = 'fresh_r2_threshold' if measure_r2 else 'fresh_tv_threshold_pct'
        for threshold in ((.8,.9,.95) if measure_r2 else (1,2,5)):
            reached = scores >= threshold if measure_r2 else scores <= threshold
            best = np.where(reached,times,np.inf).min(axis=1,keepdims=True)
            winners = reached & np.isclose(times,best,rtol=1e-9,atol=1e-9)
            for i, method in enumerate(PANELS[panel]):
                yield dict(panel=panel,order=order,law=law,grouping=grouping,method=method,
                           **{threshold_key:threshold},matched_prompts=len(set(ids)),
                           matched_conditions=len(ids),conditions_meeting_threshold=int(reached[:,i].sum()),
                           fraction_meeting_threshold=float(reached[:,i].mean()),
                           conditions_any_method_meets_threshold=int(reached.any(axis=1).sum()),
                           fraction_fastest_meeting_threshold_including_ties=float(winners[:,i].mean()),
                           median_setup_inclusive_seconds=float(medians[i]),
                           fastest_median_including_ties=bool(np.isclose(medians[i],medians.min(),rtol=1e-9,atol=1e-9)))


def coverage_rows(jobs, plan):
    """Partition scheduled prompt conditions by observed order/method outcome."""
    completed = {(job['case_id'],job['law'],job['grouping']):job for job in jobs}
    scheduled = set(product(plan.get('cases',()),plan.get('laws',()),plan.get('groupings',()))) | set(completed)
    observed_methods = {name for job in jobs for name, _ in job['index']}
    methods = plan.get('methods') or [name for name in METHODS if name in observed_methods or name in ORIGINAL_FIVE]
    totals, saved = Counter(), Counter()
    by_status = defaultdict(Counter)
    for key in sorted(scheduled):
        _, law, grouping = key
        cell = law, grouping
        job = completed.get(key)
        totals[cell] += 1
        saved[cell] += int(job is not None)
        for order,method in product(range(1,6),methods):
            row = job['index'].get((method,order),{}) if job else {}
            if job is None:
                status = 'pending_condition'
            elif job.get('status') == 'no_editable_groups':
                status = 'no_editable_groups'
            elif order > job['group_count']:
                status = 'fewer_groups_than_order'
            elif not row:
                status = 'missing_method_row'
            else:
                status = row.get('status','ok' if 'scores' in row else 'missing_status')
            counts = by_status[law,grouping,method,order,status]
            counts['n'] += 1
            scores = row.get('fresh_scores',{})
            counts['tv'] += int(finite(scores.get('total_variation')))
            counts['r2'] += int(finite(scores.get('r2')))
            counts['standalone'] += bool(job and job['timing_mode'] == 'standalone' and finite(row.get('runtime_seconds')))
    for (law,grouping,method,order,status),counts in sorted(by_status.items()):
        cell = law, grouping
        yield dict(law=law,grouping=grouping,method=method,order=order,status=status,
                   scheduled_conditions=totals[cell],saved_conditions=saved[cell],status_count=counts['n'],
                   fraction_of_scheduled=counts['n']/totals[cell],
                   fraction_of_saved=counts['n']/saved[cell] if saved[cell] and status != 'pending_condition' else None,
                   fresh_tv_available=int(counts['tv']),fresh_r2_available=int(counts['r2']),
                   standalone_time_available=int(counts['standalone']))


def reconstruction_rows(jobs):
    """Compare both R² scores on exactly the same conditions at each order."""
    for panel, methods in PANELS.items():
        for order in range(1, 6):
            samples = []
            for job in jobs:
                fit = matched_values(job, order, methods, 'same_bank_r2')
                fresh = matched_values(job, order, methods, 'fresh_r2')
                if fit is not None and fresh is not None:
                    samples.append((job, fit, fresh))
            if not samples:
                continue
            fit_values = np.array([s[1] for s in samples])
            fresh_values = np.array([s[2] for s in samples])
            redraw = [s[0].get('donor_redraw_error', {}).get('r2') for s in samples]
            for i, method in enumerate(methods):
                yield dict(panel=panel, order=order, method=method, reference_method=methods[0],
                           matched_conditions=len(samples), matched_prompts=len({s[0]['case_id'] for s in samples}),
                           median_fit_donor_r2=np.median(fit_values[:,i]),
                           median_fresh_donor_r2=np.median(fresh_values[:,i]),
                           median_exact_fit_vs_fresh_r2=np.median(redraw) if all(finite(v) for v in redraw) else None,
                           median_paired_fresh_r2_gain_vs_reference=np.median(fresh_values[:,i]-fresh_values[:,0]),
                           negative_fresh_r2_count=int((fresh_values[:,i] < 0).sum()))


def matched_r2_grid(jobs, methods, orders):
    """Prefer a full same-order match, otherwise the largest common set of methods."""
    cells = np.full((2, len(methods), len(orders)), np.nan)
    columns = []
    for j, order in enumerate(orders):
        samples = defaultdict(list)
        for job in jobs:
            values = {}
            for i, method in enumerate(methods):
                row = job['index'].get((method, order), {})
                pair = row.get('scores',{}).get('r2'), row.get('fresh_scores',{}).get('r2')
                if all(finite(v) for v in pair):
                    values[i] = pair
            if values:
                samples[tuple(values)].append((job['case_id'],values))
        if not samples:
            columns.append((0,0,False))
            continue
        # A largest observed set has no observed strict superset. All jobs
        # containing this set are therefore present in this one bucket.
        used = min(samples, key=lambda group:(-len(group),-len(samples[group]),group))
        selected = samples[used]
        for i in used:
            cells[:,i,j] = np.median([v[i] for _,v in selected],axis=0)
        columns.append((len(selected),len({case for case,_ in selected}),len(used) < len(methods)))
    return cells, columns


def r2_heatmap(pdf, jobs, orders, methods, model, png):
    cells, columns = matched_r2_grid(jobs, methods, orders)
    if not methods or not orders:
        return
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(12.1,4.0+.41*len(methods)))
    fig.subplots_adjust(left=.16,right=.90,top=.81,bottom=.28,wspace=.10)
    fig.suptitle(f'{model}  ·  Reconstruction R² by interaction order',x=.045,y=.96,ha='left',fontsize=17)
    fig.text(.045,.882,'Cell values are median R². Both panels use the same cases and methods in each column.',fontsize=10)
    palette = matplotlib.colormaps['RdBu'].copy()
    palette.set_bad('#eeeeee')
    norm = matplotlib.colors.Normalize(vmin=-1,vmax=1,clip=True)
    labels = [str(k)+(' *' if partial else '')+f'\n{n} / {p}' for k,(n,p,partial) in zip(orders,columns)]
    for ax, matrix, title in zip(axes,cells,('Fitting donors','Fresh donors')):
        im = ax.imshow(matrix,cmap=palette,norm=norm,aspect='auto')
        ax.set_title(title,fontsize=13,pad=9)
        ax.set_xticks(range(len(orders)),labels,fontsize=10)
        ax.set_yticks(range(len(methods)),[METHODS[name][0] for name in methods],fontsize=10)
        ax.set_xlabel('Maximum order     /     conditions and prompts below each order',fontsize=9,labelpad=8)
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        for (row,col), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                r,g,b,_ = palette(norm(value))
                ink = 'white' if .299*r+.587*g+.114*b < .50 else '#111111'
                label = (f'{value:.3f}' if abs(value) < 100 else f'{value:.1e}').replace('-','−')
            else:
                label,ink = '—','#636363'
            ax.text(col,row,label,ha='center',va='center',fontsize=10,color=ink)
    bar = fig.colorbar(im,cax=fig.add_axes([.925,.28,.014,.53]),ticks=[-1,0,1],extend='min')
    bar.set_label('R²',fontsize=10)
    footer = ('* Only a subset of methods shared a finite R². Dashes mark omitted methods.'
              if any(c[2] for c in columns) else 'A dash marks an order with no eligible comparison.')
    fig.text(.045,.080,footer+' The condition count can change with order.',fontsize=9)
    fig.text(.045,.043,'R² = 1 is exact. R² = 0 matches the mean predictor. Colors saturate below −1 and labels show the measured value.',fontsize=9)
    fig.savefig(png,dpi=150)
    save_page(pdf,fig)


def write_rows(path, rows):
    rows = list(rows)
    if rows:
        with path.open('w',encoding='utf-8',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def save_page(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def curves(pdf, jobs, orders, methods, panel_name, model, metrics=None, *, save_png=None, note=None):
    metrics = metrics or [('fresh_r2', 'Fresh-donor interior R²'),
               ('fresh_tv_pct', 'Fresh-donor interior TV (%)'),
               ('runtime_s', 'Standalone fit + prediction (s)'),
               ('model_rows', 'Standalone model inputs')]
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.14, wspace=.23, hspace=.45)
    fig.suptitle(f'{model}  ·  {panel_name}', x=.06, ha='left', y=.965, fontsize=18)
    handles = []
    redraw = None
    for ax, (metric, title) in zip(axes.flat, metrics):
        # Keep the same jobs across all orders whenever the data permit it.
        by_order = {order: [(i, v) for i, job in enumerate(jobs)
                            if (v := matched_values(job, order, methods, metric)) is not None]
                    for order in orders}
        available = [k for k, entries in by_order.items() if entries]
        common = set.intersection(*({i for i, _ in by_order[k]} for k in available)) if available else set()
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Maximum interaction order')
        ax.set_xticks(orders)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['right','top']].set_visible(False)
        if not common:
            ax.text(.5,.5,'No common eligible conditions', transform=ax.transAxes,
                    ha='center', color='#666666', fontsize=10)
            continue
        vals = [np.median([v for i, v in by_order[k] if i in common], axis=0) for k in available]
        lines = []
        for j, method in enumerate(methods):
            label, _, color = METHODS[method]
            series = {k:v[j] for k,v in zip(available,vals)}
            lines += ax.plot(orders, [series.get(k, np.nan) for k in orders], marker=('o','s','^','x')[j % 4],
                             ms=5, mfc='none', color=color, label=label)
        if metric in ('fresh_tv_pct','fresh_r2'):
            path, scale, _ = METRICS[metric]
            reference = [jobs[i].get('donor_redraw_error',{}).get(path[1]) for i in common]
            if all(finite(v) for v in reference):
                redraw = ax.axhline(np.median(reference)*scale,color='#52585e',ls='--',
                                    lw=1.1,label='Exact fit-bank game vs fresh donors')
        handles = lines
        n_prompts = len({jobs[i]['case_id'] for i in common})
        conditions = 'condition' if len(common) == 1 else 'conditions'
        prompts = 'prompt' if n_prompts == 1 else 'prompts'
        ax.set_title(f'{title}\n{len(common)} {conditions} · {n_prompts} {prompts}', fontsize=11)
    if handles:
        labels = [*handles, redraw] if redraw is not None else handles
        fig.legend(handles=labels, loc='upper left', bbox_to_anchor=(.05,.915),
                   ncol=len(labels), frameon=False, fontsize=10)
    if note is None:
        note = ('The sampled budget increases at higher orders to identify the coefficients.' if methods == SAMPLED
                else 'Time includes fitting and prediction. Model loading and independent reference scoring are excluded.')
    fig.text(.06,.055,'Each point is a median over the same prompt, law and grouping conditions at every displayed order in that panel.',fontsize=9)
    fig.text(.06,.031,note, fontsize=9)
    if save_png:
        fig.savefig(save_png, dpi=150)
    save_page(pdf, fig)


def rankings(pdf, stats, order, model):
    cells = {key[2] for key in stats if key[0:2] == ('main', 'law_group') and key[3] == order}
    if not cells:
        return
    laws = sorted({law for law, _ in cells})
    groups = sorted({group for _, group in cells})
    height = max(6, .48*len(groups)+2.4)
    fig, axes = plt.subplots(1,3,figsize=(15.4,height))
    fig.subplots_adjust(left=.13, right=.98, bottom=.12, top=1-1.42/height, wspace=.57)
    fig.suptitle(f'{model}  ·  Order {order}', x=.05, ha='left', fontsize=17, y=.98)
    fig.text(.05,1-.65/height,'L = lattice     F = F-SII     K = k-SII     S = Sobol',fontsize=10)
    for ax, metric, title in zip(axes, ('fresh_r2','fresh_tv_pct','runtime_s'),
                                 ('Highest median fresh R²', 'Lowest median fresh TV (%)', 'Fastest median standalone time (s)')):
        colors = np.ones((len(groups),len(laws),4))
        labels = []
        for i, group in enumerate(groups):
            for j, law in enumerate(laws):
                data = stats.get(('main','law_group',(law,group),order,metric))
                if not data:
                    labels.append((i,j,'—'))
                    continue
                pick = max if metric == 'fresh_r2' else min
                value = pick(v['median'] for v in data.values())
                winners = [name for name, v in data.items() if np.isclose(v['median'], value, atol=1e-9, rtol=1e-9)]
                if len(winners) == 1:
                    rgb = np.array(matplotlib.colors.to_rgb(METHODS[winners[0]][2]))
                    colors[i,j,:3] = .15 * rgb + .85
                txt = '/'.join(METHODS[w][1] for w in winners)
                labels.append((i,j,f'{txt}  {value:.3g}\nn={data[winners[0]]["prompts"]}'))
        ax.imshow(colors, aspect='auto')
        for i,j,txt in labels:
            ax.text(j,i,txt,ha='center',va='center',fontsize=8)
        ax.set_xticks(range(len(laws)),laws,rotation=12)
        ax.set_yticks(range(len(groups)),[g.replace('_',' ') for g in groups],fontsize=9)
        ax.set_title(title, fontsize=12, pad=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.text(.05,.042,'n counts distinct prompts shared by the four methods in each cell. Ties at numerical precision share a cell. A dash marks missing paired results.', fontsize=9)
    fig.text(.05,.020,'The scored and timed prompt sets may differ. The CSV gives each method’s score, paired differences and timing ratios.', fontsize=9)
    save_page(pdf,fig)


def ordered_examples(jobs, limit):
    by_case = defaultdict(list)
    by_task = defaultdict(list)
    for job in jobs:
        if not by_case[job['case_id']]:
            by_task[job['task']].append(job['case_id'])
        by_case[job['case_id']].append(job)
    # Selection is independent of performance, with prompts balanced by task.
    cases = ((round_id, task_id, case)
             for round_id, block in enumerate(zip_longest(*(sorted(by_task[t]) for t in sorted(by_task))))
             for task_id, case in enumerate(block) if case is not None)
    produced = 0
    for i, (round_id, task_id, case) in enumerate(cases):
        if produced >= limit:
            return
        law = LAW_ORDER[(round_id+task_id) % len(LAW_ORDER)]
        group = GROUP_ORDER[i % len(GROUP_ORDER)]
        candidates = sorted(by_case[case], key=lambda j: (j['law'] != law, j['grouping'] != group,
                                                           j['law'],j['grouping']))
        for job in candidates:
            # Use the order showing the most methods on this same sentence.
            orders = sorted({k for _, k in job['index']}, key=lambda k: (
                -sum('local_terms' in job['index'].get((method, k), {}) for method in METHODS),
                abs(k-3), k))
            for k in orders:
                if all('local_terms' in job['index'].get((m,k),{}) for m in CORE):
                    produced += 1
                    yield job, k
                    break
            else:
                continue
            break


def marked_lines(native, groups, width=112):
    text = native['text']
    positions = [set() for _ in text]
    for group_id, group in enumerate(groups, 1):
        for index in group:
            start,end = native['offsets'][index]
            if not (0 <= start <= end <= len(text)):
                raise ValueError(f'Invalid token offset for {native["case_id"]}')
            for pos in range(start,end):
                positions[pos].add(group_id)
    chars = []
    styles = []
    for keys, block in groupby(zip(text,positions), key=lambda x: tuple(sorted(x[1]))):
        words = ''.join(v[0] for v in block)
        prefix = '['+'/'.join('G'+str(k) for k in keys)+']' if keys else ''
        chars.extend(prefix + words)
        styles.extend([keys[0] if keys else 0] * (len(prefix)+len(words)))
    wrapped = []
    wrapper = textwrap.TextWrapper(width=width,expand_tabs=False,replace_whitespace=False,drop_whitespace=False)
    cursor = 0
    for line in ''.join(chars).split('\n'):
        for chunk in wrapper.wrap(line) or ['']:
            wrapped.append([(k,''.join(c for c,_ in block)) for k,block in
                            groupby(zip(chunk, styles[cursor:cursor+len(chunk)]), key=lambda x:x[1])])
            cursor += len(chunk)
        cursor += 1
    return wrapped


def gallery_terms(terms):
    effects = sorted((t for t in terms if t['groups'] and finite(t['value'])),
                     key=lambda t: -abs(t['value']))
    nonzero = [t for t in effects if t['value'] != 0]
    top = nonzero[:3]
    joint = next((t for t in nonzero if len(t['groups']) > 1),None)
    if joint and all(len(t['groups']) == 1 for t in top):
        top.append(joint)
    if not top and effects:
        return [next((t for t in effects if len(t['groups']) > 1),effects[0])], True
    return top, False


def blind_assignment(methods, model, case_id):
    digest = sha256(f'blind-v1\0{model}\0{case_id}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    return {str(m):f'E{i}' for i,m in enumerate(rng.permutation(sorted(methods)),1)}


def gallery_page(pdf, native, job, order, model, blind=False):
    lines = marked_lines(native, job['groups'])
    methods = [m for m in METHODS if 'local_terms' in job['index'].get((m,order),{})]
    labels = blind_assignment(methods, model, native['case_id']) if blind else {m:METHODS[m][0] for m in methods}
    methods = list(labels)
    top_terms = {m:gallery_terms(job['index'][m,order]['local_terms']) for m in methods}
    peak = max((abs(t['value']) for top,_ in top_terms.values() for t in top), default=0) or 1
    height = 3.36 + len(lines)*.21 + len(methods)*.93
    fig = plt.figure(figsize=(12,height))
    def put(x,y,text,**style):
        fig.text(x/12, 1-y/height, text, va='top', parse_math=False, **style)
    head = job['index'][methods[0],order]
    put(.5,.29,f'{model}  ·  {native["task"]}',size=16,weight='bold')
    put(.5,.67, f'Focus token {native["focus_token"]!r}     Model probability {100*head["local_truth"]:.2f}%'
        f'     Original label {native["gold_label"]}     Model choice {native["model_label"]}', size=11)
    put(.5,.99, f'{job["law"]} donor law    /    {job["grouping"]} groups    /    order {order}    /    {job["case_id"]}',
        size=9,color='#555555')
    y = 1.41
    size = 10
    for line in lines:
        x = .5
        for g, chars in line:
            bbox = dict(facecolor=GROUP_COLORS[(g-1)%len(GROUP_COLORS)],edgecolor='none',pad=.12) if g else None
            put(x,y,chars,size=size,fontfamily='DejaVu Sans Mono',bbox=bbox)
            x += len(chars)*size*.60205/72
        y += .21
    y += .22
    put(.5,y,'Contributions to the focus token at the intact sentence',size=12,weight='bold')
    y += .43
    for m in methods:
        rec = job['index'][m,order]
        put(.5,y,labels[m],weight='bold',size=11,color='#303030' if blind else METHODS[m][2])
        if not blind:
            put(2.2,y,f'Baseline {100*rec["local_baseline"]:.2f}%     Reconstructed {100*rec["local_prediction"]:.2f}%',size=10)
        top, all_zero = top_terms[m]
        for j,t in enumerate(top):
            x = .5 + 2.78*j
            desc = ' × '.join('G'+str(i+1) for i in t['groups'])
            put(x,y+.27,f'{desc}   {100*t["value"]:+.3g} pp',size=9.6)
            origin = (x+1.10)/12
            end = origin + (t['value']/peak)*1.05/12
            yline = 1 - (y+.56)/height
            fig.add_artist(Line2D([origin,origin], [yline-.047/height,yline+.047/height],
                                  transform=fig.transFigure, color='#84898e', linewidth=.8))
            fig.add_artist(Line2D([origin,end], [yline,yline], transform=fig.transFigure,
                                  solid_capstyle='butt', linewidth=4,
                                  color='#454545' if blind else ('#367348' if t['value'] > 0 else '#ae5536')))
        if all_zero:
            put(3.35,y+.27,'Every saved term ties at zero. One tied term is shown.',size=9.6)
        elif not top:
            put(.5,y+.27,'No nonempty contribution was saved.',size=9.6)
        y += .93
    put(.5,y+.03,'pp are signed probability points. Bars share one scale on this page. Three strongest saved terms plus a joint term when available.',size=9)
    if blind:
        put(.5,y+.23,'Group numbers mark token positions above. Explanation codes are assigned separately on each prompt.',size=9)
    else:
        put(.5,y+.23,'Group numbers mark token positions above. A signed Sobol bar evaluates the local ANOVA component at this sentence.',size=9)
        put(.5,y+.43,'The Sobol baseline averages all coalitions. The other baselines use the donor-only prediction.',size=9)
    save_page(pdf,fig)
    return labels


def draw_gallery(tmp, gallery, natives, model, blind):
    name = 'examples_blind.pdf' if blind else 'examples.pdf'
    keys, ratings = [], []
    with PdfPages(tmp/name) as pdf:
        if blind:
            fig = plt.figure(figsize=(11.7,6.1))
            fig.text(.06,.89,'Sentence explanation ratings',fontsize=20)
            fig.text(.06,.77,'Judge each explanation independently for the indicated focus token. Enter both ratings and your rater ID in a copy of the sheet.',fontsize=11)
            fig.text(.06,.63,'Phrase coherence',fontsize=13,weight='bold')
            fig.text(.06,.56,'0   No coherent relationship is apparent.\n1   Some highlighted words or groups have a plausible relationship.\n2   The highlighted groups form a clear phrase or meaningful relationship in context.',fontsize=11,va='top',linespacing=1.5)
            fig.text(.06,.30,'Decision relevance',fontsize=13,weight='bold')
            fig.text(.06,.23,'0   No evident link to the model’s indicated prediction.\n1   An indirect or ambiguous link to that prediction.\n2   A clear link to that prediction, considering the sign of the displayed contributions.',fontsize=11,va='top',linespacing=1.5)
            save_page(pdf,fig)
        for job, order in gallery:
            original = read(job['path'])
            original['index'] = {(r['method'],r['order']):r for r in original.pop('rows')}
            labels = gallery_page(pdf,natives[job['case_id']],original,order,model,blind)
            if blind:
                for method,code in labels.items():
                    row = dict(model=model,case_id=job['case_id'],task=job['task'],law=job['law'],
                               grouping=job['grouping'],order=order,explanation=code)
                    keys.append(dict(**row,method=method))
                    ratings.append(dict(**row,rater_id='',phrase_coherence_0_to_2='',
                                        decision_relevance_0_to_2='',comment=''))
    if blind:
        write_rows(tmp/'blind_key.csv',keys)
        write_rows(tmp/'ratings_blank.csv',ratings)


def write_report(run_dir, output_dir=None, examples=36, *, blind=False):
    from compare_game import attach_index_errors

    run_dir = Path(run_dir).resolve()
    out = Path(output_dir).resolve() if output_dir else run_dir/'report'
    if out.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Choose an output directory outside the code repository')
    if examples < 0:
        raise ValueError('examples must be nonnegative')
    jobs, natives = [], {}
    for native_path in sorted(run_dir.glob('cases/*/native.json')):
        native = read(native_path)
        natives[native['case_id']] = native
        for file in sorted(native_path.parent.glob('jobs/*.json')):
            j = read(file)
            j['index'] = {}
            j['path'] = file
            rows = j.pop('rows')
            attach_index_errors(rows)
            for row in rows:
                if row['method'] not in METHODS:
                    continue
                # Large interaction lists are needed only for the selected gallery cases.
                if 'local_terms' in row:
                    row['local_terms'] = None
                row.pop('backend', None)
                for phase in ('scores', 'fresh_scores', 'endpoint_scores'):
                    if phase in row:
                        names = {path[1] for path, _, _ in METRICS.values() if path[0] == phase}
                        row[phase] = {key:row[phase].get(key) for key in names}
                setup = j.get('setup_seconds')
                if finite(setup) and finite(row.get('runtime_seconds')):
                    row['setup_seconds'] = setup
                    row['runtime_with_setup'] = row['runtime_seconds'] + setup
                if finite(row.get('strongest_removal')) and finite(row.get('mean_matched_size_removal')):
                    row['excess_removal'] = row['strongest_removal'] - row['mean_matched_size_removal']
                j['index'][row['method'],row['order']] = row
            j['correct'] = 'correct' if native['gold_label'] == native['model_label'] else 'wrong'
            jobs.append(j)
    if not jobs:
        raise ValueError('No completed method-comparison records in the run directory')
    plan = read(run_dir/'plan.json') if (run_dir/'plan.json').exists() else {}
    model = plan.get('model', run_dir.name)
    if isinstance(model,dict):
        model = model.get('model', model.get('name',run_dir.name))
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        gallery = list(ordered_examples(jobs,examples))
        if blind:
            if not gallery:
                raise ValueError('No matched explanations are available for the blinded gallery')
            template = out/'ratings_blank.csv'
            if template.is_file():
                with template.open(encoding='utf-8',newline='') as handle:
                    if any(any(row.get(k) for k in ('rater_id','phrase_coherence_0_to_2',
                                                    'decision_relevance_0_to_2','comment'))
                           for row in csv.DictReader(handle)):
                        raise ValueError(f'Ratings have been entered in {template}. Choose a separate output directory.')
            draw_gallery(tmp,gallery,natives,model,True)
            for path in tmp.iterdir():
                path.replace(out/path.name)
            return out
        stats = summaries(jobs)
        write_rows(tmp/'coverage.csv',coverage_rows(jobs,plan))
        write_rows(tmp/'reconstruction_by_order.csv',reconstruction_rows(jobs))
        write_csv(tmp/'comparisons.csv', stats)
        write_rows(tmp/'uncertainty.csv',prompt_uncertainty(jobs))
        write_rows(tmp/'runtime_targets.csv',runtime_targets(jobs))
        write_rows(tmp/'runtime_r2_targets.csv',runtime_targets(jobs,'fresh_r2'))
        orders = sorted({k for j in jobs for _,k in j['index']})
        with PdfPages(tmp/'report.pdf') as pdf:
            reconstruction_metrics = [
                ('same_bank_r2', 'Fit-donor reconstruction R²'),
                ('fresh_r2', 'Fresh-donor reconstruction R²'),
                ('fresh_rmse', 'Fresh-donor RMSE (probability per coordinate)'),
                ('fresh_tv_pct', 'Fresh-donor total variation (%)'),
            ]
            observed = {method for j in jobs for method, _ in j['index']}
            methods = [method for method in METHODS if method in plan.get('methods',observed)]
            r2_heatmap(pdf,jobs,orders,methods,model,tmp/'r2_all_methods.png')
            curves(pdf,jobs,orders,CORE,'Prediction reconstruction',model,reconstruction_metrics,
                   save_png=tmp/'reconstruction.png',
                   note='R² = 1 − squared error / variation around the channel means. One is perfect. Zero equals the mean predictor. R² can be negative.')
            curves(pdf,jobs,orders,CORE,'Decision recovery and runtime',model,[
                ('fresh_winner_agreement_pct','Winner recovered (%)'),
                ('fresh_top5_overlap_pct','Overlap of five leading tokens (%)'),
                ('runtime_s','Standalone fit + prediction (s)'),
                ('model_rows','Standalone model inputs'),
            ])
            curves(pdf,jobs,orders,CORE,'Local interventions and setup cost',model,[
                ('strongest_removal_pp','Top-term removal · |focus probability change| (pp)'),
                ('excess_removal_pp','Top-term change minus same-size mean (pp)'),
                ('runtime_with_setup_s','Standalone fit + prediction + setup (s)'),
                ('term_count','Interaction terms'),
            ])
            if any(k[0] == 'sampled' for k in stats):
                curves(pdf,jobs,orders,SAMPLED,'Exact and sampled F-SII',model,[
                    *reconstruction_metrics[:2],
                    ('index_rmse','Native winner coefficient RMSE vs exact F-SII'),
                    ('runtime_s','Standalone fit + prediction (s)'),
                ], note=(f"Sampled fits use a fixed nominal budget of {plan['coalition_budget']} coalitions."
                         if plan.get('coalition_budget') is not None else None))
            if any(k[0] == 'sampled_ksii' for k in stats):
                curves(pdf,jobs,orders,SAMPLED_KSII,'Exact and sampled k-SII',model,[
                    *reconstruction_metrics[:2],
                    ('index_rmse','Native winner coefficient RMSE vs exact k-SII'),
                    ('runtime_s','Standalone fit + prediction (s)'),
                ])
            for k in orders:
                rankings(pdf,stats,k,model)
        if gallery:
            draw_gallery(tmp,gallery,natives,model,False)
        for path in tmp.iterdir():
            path.replace(out/path.name)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--examples',type=int,default=36)
    parser.add_argument('--blind',action='store_true',help='Only export the blinded gallery, separate decoding key and blank rating sheet.')
    args = parser.parse_args()
    print(write_report(args.run_dir,args.output_dir,args.examples,blind=args.blind))
