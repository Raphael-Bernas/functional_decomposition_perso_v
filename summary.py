"""Export CSVs from an in-progress or complete study results directory."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median, mean
from tempfile import NamedTemporaryFile


CONDITION = ('profile', 'law', 'grouping', 'target', 'epsilon', 'cutoff', 'exhaustive')
NATIVE = ('constrained_correct', 'unrestricted_correct', 'unrestricted_label_text_correct',
          'gold_probability', 'gold_rank',
          'answer_mass', 'unrestricted_top1_probability', 'gold_log_odds')
NATIVE_PREDICTIONS = ('gold_index', 'constrained_prediction', 'gold_token_id', 'unrestricted_prediction',
                      'top1_text')
COST = ('group_count', 'computed_nodes', 'retained_nodes', 'expanded_nodes', 'maximum_order',
        'search_seconds', 'total_seconds', 'distinct_anchor_rows', 'distinct_holdout_rows')
ORACLE_COST = ('unique_queries', 'requested_rows', 'evaluated_rows', 'oracle_batches', 'oracle_seconds')
MODEL_COST = ('model_rows', 'model_forwards', 'model_seconds', 'cache_hits')
ORDER_VALUES = ('count', 'energy_sum', 'energy_median', 'joint_energy', 'incremental_r2', 'cumulative_r2')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def _write(path, columns, rows):
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def _numeric(values):
    return [value for value in values if isinstance(value, (int, float)) and isfinite(value)]


def _describe(values):
    values = _numeric(values)
    return dict(n=len(values), mean=mean(values) if values else None,
                median=median(values) if values else None)


def _native_rows(results, cases):
    rows = []
    for case in cases:
        model = _read(results / 'cases' / case['id'] / 'native.json').get('model', {})
        rows.append(dict(case=case['id'], task=case['task'], status='scored' if model else 'pending',
                         **{name: model.get(name) for name in (*NATIVE_PREDICTIONS, *NATIVE)}))
    return rows


def _cost(result):
    values = {name: result.get(name) for name in COST}
    for section in ('search', 'holdout'):
        values.update({f'{section}_{key}': (result.get(section) or {}).get(key) for key in ORACLE_COST})
    grouping = result.get('grouping') or {}
    values['partition_seconds'] = grouping.get('partition_seconds')
    values.update({f'model_{key.removeprefix("model_")}': result.get('cost', {}).get(key) for key in MODEL_COST})
    values.update({f'calibration_{key}': grouping.get('calibration_cost', {}).get(key) for key in MODEL_COST})
    return values


def summarize(results_dir, output_dir=None):
    results = Path(results_dir).resolve()
    out = Path(output_dir).resolve() if output_dir is not None else results / 'summary'
    if out.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Pass an external output directory')
    cases = _read(results / 'plan.json')['cases']
    out.mkdir(parents=True, exist_ok=True)

    native = _native_rows(results, cases)
    _write(out / 'native_items.csv', ('case', 'task', 'status', *NATIVE_PREDICTIONS, *NATIVE), native)
    native_by_task = defaultdict(list)
    for row in native:
        native_by_task[row['task']].append(row)
    native_by_task['all_tasks'] = native
    native_summary = (
        dict(task=task, planned=len(rows), scored=sum(row['status'] == 'scored' for row in rows),
             metric=key, **_describe(row[key] for row in rows))
        for task, rows in sorted(native_by_task.items()) for key in NATIVE
    )
    _write(out / 'native_by_task.csv', ('task', 'planned', 'scored', 'metric', 'n', 'mean', 'median'), native_summary)

    items, planned, statuses, metrics = [], Counter(), Counter(), defaultdict(list)
    signatures, panels, orders, eligible = {}, defaultdict(set), defaultdict(dict), defaultdict(Counter)
    for case, native_row in zip(cases, native):
        for job in case['conditions']:
            case_id, condition_id = case['id'], job['id']
            task_keys = (case['task'], 'all_tasks')
            signatures[condition_id] = {key: job.get(key) for key in CONDITION}
            panels[condition_id].update(job.get('panels', ()))
            result = _read(results / 'cases' / case_id / 'jobs' / (condition_id + '.json'))
            status = result.get('status', 'pending')
            holdout = result.get('holdout') or {}
            holdout_status = holdout.get('status', 'unavailable' if result else 'pending')
            cost = _cost(result)
            items.append(dict(case=case_id, task=case['task'], condition_id=condition_id,
                              **signatures[condition_id], panels='|'.join(job.get('panels', ())),
                              search_status=status, holdout_status=holdout_status, reason=result.get('reason'),
                              equivalent_to=result.get('equivalent_to'),
                              original_prompt_correct=native_row.get('constrained_correct'), **cost))
            for task in task_keys:
                core = (task, condition_id)
                planned[core] += 1
                statuses[(*core, 'search', status)] += 1
                statuses[(*core, 'holdout', holdout_status)] += 1
                for key, value in cost.items():
                    # Model throughput reflects cache state at the time this search
                    # ran. An equivalent condition points to shared device work.
                    if key.startswith(('model_', 'calibration_')) and result.get('equivalent_to'):
                        continue
                    if value is not None:
                        metrics[(*core, 'cost', key)].append(value)
                for split, scores in result.get('scores', {}).items():
                    for key, value in scores.items():
                        metrics[(*core, split, key)].append(value)
                for target, splits in result.get('projected_scores', {}).items():
                    for split, scores in splits.items():
                        for key, value in scores.items():
                            metrics[(*core, f'{split}_projected_{target}', key)].append(value)
                for split, entries in (('anchor', result.get('orders')), ('holdout', holdout.get('orders'))):
                    if entries is not None:
                        eligible[(*core, split)][result.get('group_count', 0)] += 1
                    for entry in entries or ():
                        order_cache = orders[(*core, split, entry['order'])]
                        for key in ORDER_VALUES:
                            order_cache.setdefault(key, []).append(entry.get(key))

    item_columns = ('case', 'task', 'condition_id', *CONDITION, 'panels', 'search_status', 'holdout_status',
                    'reason', 'equivalent_to', 'original_prompt_correct', *_cost({}))
    _write(out / 'condition_items.csv', item_columns, items)
    condition_columns = ('task', 'condition_id', *CONDITION, 'panels', 'planned')

    def description(task, condition):
        return dict(task=task, condition_id=condition, **signatures[condition],
                    panels='|'.join(sorted(panels[condition])), planned=planned[(task, condition)])

    _write(out / 'condition_status.csv', (*condition_columns, 'phase', 'status', 'count'), (
        dict(**description(task, condition), phase=phase, status=status, count=count)
        for (task, condition, phase, status), count in sorted(statuses.items())
    ))
    _write(out / 'condition_metrics.csv', (*condition_columns, 'split', 'metric', 'n', 'mean', 'median'), (
        dict(**description(task, condition), split=split, metric=name, **_describe(values))
        for (task, condition, split, name), values in sorted(metrics.items())
    ))

    order_columns = (*condition_columns, 'split', 'order', 'eligible_prompts', 'retained_prompts',
                     'retained_prompt_fraction', 'mean_count_all_eligible', 'median_count_all_eligible',
                     'mean_energy_sum_all_eligible', 'metric', 'n', 'mean', 'median')

    def order_rows():
        for (task, condition, split), counts in sorted(eligible.items()):
            for order in range(1, max(counts, default=0)+1):
                n = sum(count for width, count in counts.items() if width >= order)
                entries = orders.get((task, condition, split, order), {})
                retained = len(entries.get('count', ()))
                counts_all = _numeric(entries.get('count', ())) + [0] * (n - retained)
                energy_total = sum(_numeric(entries.get('energy_sum', ())))
                for name in ORDER_VALUES:
                    yield dict(
                        **description(task, condition), split=split, order=order,
                        eligible_prompts=n, retained_prompts=retained, retained_prompt_fraction=retained/n,
                        mean_count_all_eligible=mean(counts_all), median_count_all_eligible=median(counts_all),
                        mean_energy_sum_all_eligible=energy_total/n, metric=name,
                        **_describe(entries.get(name, ())),
                    )

    _write(out / 'interaction_orders.csv', order_columns, order_rows())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    print(summarize(args.results_dir, args.output_dir))


if __name__ == '__main__':
    main()
