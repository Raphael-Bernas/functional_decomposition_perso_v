import csv
import json
from pathlib import Path
import sqlite3

from frontier_report import build_report, paired, thresholds


def fit(method='lattice', **changes):
    row = dict(case='p1', split='evaluation', intervention='deletion', table='B', d=6,
               anchor_n=8, seed=0, timing_mode='metered_replay', variant='primary', order=None,
               budget=64, method=method, status='ok', queries=19, terms=3, local_r2=.98,
               val_r2=.98, local_sse=.1, local_sst=5., fit_seconds=.1,
               compression=[dict(terms=1, val_r2=.6, local_r2=.5), dict(terms=3, val_r2=.98, local_r2=.98)])
    return row | changes


def test_select_by_validation_never_switch_on_failed_audit():
    rows = [fit(queries=9, val_r2=.95, local_r2=.2), fit(queries=10, val_r2=.96, local_r2=1),
            fit(queries=8, val_r2=.94, local_r2=1)]
    result = next(r for r in thresholds(rows) if r['target']==.95)
    assert result['validation_reached'] and not result['audit_confirmed'] and result['queries'] == 9


def test_pairing_requires_identical_condition_and_reports_censoring():
    comp = fit('kernel', order=2)
    rows = [fit(), comp, comp|dict(case='p2'), comp|dict(budget=128), comp|dict(anchor_n=4),
            comp|dict(seed=1), comp|dict(timing_mode='cold'), comp|dict(variant='order_slice'),
            comp|dict(order=3,status='query_budget',local_r2=None)]
    result = paired(rows)
    assert len(result)==2 and result[0]['paired_score'] and not result[1]['paired_score']
    assert 'cold_time_ratio_comparator_to_lattice' not in result[0]


def test_summary_makes_two_tables_scope_and_coverage_explicit(tmp_path, monkeypatch):
    # Plot validity is checked separately by live rendering; only storage/aggregation here.
    monkeypatch.setattr('frontier_report._plots', lambda dest, manifest: None)
    path = tmp_path/'results.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('create table fits(payload TEXT NOT NULL)')
        rows = [fit('kernel', order=3), fit(), fit(table='A', budget=None),
                fit(method='interpreto_sobol',table='attribution',local_r2=None)]
        db.executemany('insert into fits values(?)', [(json.dumps(r),) for r in rows])
    (tmp_path/'manifest.json').write_text(json.dumps({'cases':[dict(id='p1',split='evaluation'),dict(id='p2',split='development')],
        'conditions':[dict(case='p1',intervention='deletion'),dict(case='p2',intervention='all_contextual')]}))
    counts = build_report(tmp_path)
    assert counts['planned_conditions']==2 and counts['observed_conditions']==1
    dest = tmp_path/'report'
    def read(name):
        with (dest/name).open() as f:
            return list(csv.DictReader(f))
    assert len(read('sampled.csv'))==2 and len(read('exact.csv'))==1 and len(read('attribution.csv'))==1
    assert next(r for r in read('condition_coverage.csv') if r['case']=='p2')['recorded_rows']=='0'
    assert all(r['method']!='interpreto_sobol' for r in read('validation_selected_thresholds.csv'))
    confirmed = [r for r in read('threshold_win_counts.csv') if r['target']=='.95' or r['target']=='0.95']
    assert confirmed[0]['both_reached']=='1' and confirmed[0]['lattice_query_wins']=='0'
    rows = read('frontiers_by_condition.csv')
    assert any(r['axis']=='native_terms' and r['chosen_cost']=='3' and r['allowance']=='4' for r in rows)


def test_minimum_displayed_terms_differs_from_cheapest_uncompressed_fit():
    from frontier_report import _term_thresholds
    rows=[fit(queries=9,terms=12,compression=[dict(terms=1,val_r2=.2,local_r2=.99),dict(terms=8,val_r2=.97,local_r2=.97)]),
          fit(queries=30,terms=10,compression=[dict(terms=2,val_r2=.96,local_r2=.8),dict(terms=4,val_r2=.99,local_r2=.99)])]
    result=next(r for r in _term_thresholds(rows) if r['basis']=='compression' and r['target']==.95)
    assert result['terms']==2 and result['queries']==30 and not result['audit_confirmed']
    query=next(r for r in thresholds(rows) if r['target']==.95)
    assert query['terms']==12 and query['queries']==9
