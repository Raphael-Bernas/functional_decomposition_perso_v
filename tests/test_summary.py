import csv
import json

from summary import summarize


def test_summary_uses_planned_denominators_and_preserves_partial_conditions(tmp_path):
    def save(path, value):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    result = dict(id='condition', profile='main', law='zipf', grouping='word', target='choice_probability',
                  epsilon=.05, cutoff=True, exhaustive=False, panels=['base'])
    save('plan.json', {'cases': [dict(id=name, task='science', conditions=[result]) for name in ('one', 'two')]})
    save('cases/one/native.json', {'model': {'constrained_correct': True, 'unrestricted_correct': False}})
    save('cases/one/jobs/condition.json', {
        'status': 'frontier_exhausted', 'group_count': 2, 'holdout': {'status': 'complete', 'orders': []},
        'orders': [{'order': 1, 'count': 2, 'energy_sum': 8, 'cumulative_r2': .5}],
        'scores': {'holdout': {'r2': -.25, 'pearson': None}},
    })
    out = summarize(tmp_path)

    def read(name):
        with (out / (name + '.csv')).open(newline='') as handle:
            return list(csv.DictReader(handle))

    states = {(r['phase'], r['status']): (int(r['count']), int(r['planned']))
              for r in read('condition_status') if r['task'] == 'science'}
    assert states == {('search', 'frontier_exhausted'): (1, 2), ('search', 'pending'): (1, 2),
                      ('holdout', 'complete'): (1, 2), ('holdout', 'pending'): (1, 2)}
    item_native = {r['case']: r['constrained_correct'] for r in read('native_items')}
    assert item_native == {'one': 'True', 'two': ''}
    metric = next(r for r in read('condition_metrics') if r['task'] == 'science' and r['metric'] == 'r2')
    assert (metric['n'], metric['mean']) == ('1', '-0.25')
    orders = {(r['split'], r['order']): (r['eligible_prompts'], r['retained_prompts'], r['mean_count_all_eligible'])
              for r in read('interaction_orders') if r['task'] == 'science' and r['metric'] == 'count'}
    assert orders == {('anchor', '1'): ('1', '1', '2'), ('anchor', '2'): ('1', '0', '0'),
                      ('holdout', '1'): ('1', '0', '0'), ('holdout', '2'): ('1', '0', '0')}
