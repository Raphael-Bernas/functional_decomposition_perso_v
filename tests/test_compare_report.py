import pytest

pytest.importorskip('matplotlib')

from compare_report import CORE, marked_lines, ordered_examples, summaries


def checkpoint(case, timing='standalone'):
    rows = {}
    for method in CORE:
        rows[method, 2] = dict(runtime_seconds=2, fresh_scores=dict(r2=.8), local_terms=[])
    return dict(case_id=case, law='coherent', grouping='position', correct='correct',
                task='toy', timing_mode=timing, index=rows)


def test_timing_and_fidelity_use_their_own_matched_cohorts():
    standalone, shared, partial = checkpoint('a'), checkpoint('b', 'shared'), checkpoint('c')
    partial['index'].pop(('sobol',2))
    empty = checkpoint('d')
    empty['index']['lattice',2]['fresh_scores']['r2'] = None
    data = summaries([standalone, shared, partial, empty])
    assert data['main','all','all',2,'runtime_s']['lattice']['n'] == 2
    assert data['main','all','all',2,'fresh_r2']['lattice']['n'] == 2
    assert ('sampled','all','all',2,'fresh_r2') not in data


def test_examples_skip_unavailable_prompts_and_preserve_distinct_repeated_token_spans():
    partial, present = checkpoint('a'), checkpoint('b')
    partial['index']['lattice',2].pop('local_terms')
    assert list(ordered_examples([partial,present],1)) == [(present,2)]
    native = dict(text='A wolf and a wolf',case_id='b',offsets=[(2,6),(13,17)])
    lines = marked_lines(native, [[0],[1]], width=10)
    text = ''.join(value for line in lines for _,value in line)
    assert text == 'A [G1]wolf and a [G2]wolf'


def test_gallery_rotates_donors_within_each_task():
    jobs = []
    laws = ('mask', 'coherent', 'uniform', 'zipf')
    for task in ('a','b','c','d'):
        for i in range(4):
            for law in laws:
                item = checkpoint(task+str(i))
                item.update(task=task,law=law)
                jobs.append(item)
    selected = list(ordered_examples(jobs,36))
    for task in ('a','b','c','d'):
        assert {job['law'] for job, order in selected if job['task'] == task} == set(laws)


def test_gallery_prefers_an_order_where_all_five_fit():
    job = checkpoint('a')
    for method in CORE:
        job['index'][method, 3] = dict(local_terms=[])
    job['index']['shapiq_fsii_sampled', 2] = dict(local_terms=[])
    job['index']['shapiq_fsii_sampled', 3] = dict(status='rank_deficient')
    assert list(ordered_examples([job],1)) == [(job,2)]


def test_prompt_uncertainty_pairs_before_resampling_and_suppresses_sparse_timing():
    from compare_report import prompt_uncertainty

    first = checkpoint('first')
    first['index']['lattice',2]['fresh_scores']['total_variation'] = .01
    first['index']['sobol',2].update(runtime_seconds=4, fresh_scores={'total_variation':.02})
    # Two identical conditions from the first prompt should count as one prompt.
    second = checkpoint('second','shared')
    second['index']['lattice',2]['fresh_scores']['total_variation'] = .04
    second['index']['sobol',2]['fresh_scores']['total_variation'] = .01
    rows = {r['metric']:r for r in prompt_uncertainty([first,first,second],resamples=500)
            if r['method'] == 'sobol'}
    tv = rows['fresh_tv_difference_pp']
    assert tv['estimate'] == pytest.approx(-1)
    assert (tv['matched_prompts'],tv['matched_conditions']) == (2,3)
    assert tv['ci95_low'] <= tv['estimate'] <= tv['ci95_high']
    runtime = rows['standalone_geometric_runtime_ratio']
    assert runtime['estimate'] == pytest.approx(2)
    assert runtime['ci95_low'] is None and runtime['bootstrap_draws'] == 0


def test_zero_valued_joint_term_is_shown_as_a_tie():
    from compare_report import gallery_terms

    single = dict(groups=[0],value=0)
    joint = dict(groups=[0,1],value=0)
    assert gallery_terms([single,joint]) == ([joint],True)
    assert gallery_terms([]) == ([],False)


def test_blinded_codes_are_stable_case_specific_and_anonymous():
    from compare_report import blind_assignment

    assigned = blind_assignment(CORE,'model','1')
    assert set(assigned.values()) == {'E1','E2','E3','E4'}
    assert assigned == blind_assignment(CORE[::-1],'model','1')
    assert assigned != blind_assignment(CORE,'model','2')


def test_runtime_targets_require_matched_fidelity_and_elapsed_and_include_boundary():
    from compare_report import runtime_targets

    first, shared, partial = checkpoint('first'), checkpoint('shared','shared'), checkpoint('partial')
    for job in (first, shared, partial):
        for rec in job['index'].values():
            rec.update(fresh_scores={'total_variation':.02},runtime_with_setup=5)
    partial['index']['sobol',2].pop('runtime_with_setup')
    rows = {r['fresh_tv_threshold_pct']:r for r in runtime_targets([first, shared, partial])
            if r['law']=='all' and r['method']=='lattice'}
    assert rows[1]['fraction_meeting_threshold'] == 0
    assert rows[2]['fraction_meeting_threshold'] == 1
    assert rows[5]['matched_conditions'] == 1
    assert rows[5]['median_setup_inclusive_seconds'] == 5


def test_coverage_accounts_for_every_planned_prompt_including_ineligible_orders():
    from compare_report import coverage_rows

    job = checkpoint('done')
    job.update(group_count=2, status='complete')
    job['index']['shapiq_fsii_sampled',1] = dict(status='saturates_full_grid')
    job['index']['shapiq_fsii_sampled',2] = dict(status='rank_deficient')
    job['index']['lattice',1] = dict(status='ok', fresh_scores={'r2':.92,'total_variation':.02},runtime_seconds=2.)
    empty = dict(job,case_id='empty',status='no_editable_groups',group_count=0,index={})
    plan = dict(cases=['done','empty','pending'],laws=['coherent'],groupings=['position'])
    rows = list(coverage_rows([job,empty], plan))
    def select(method,order):
        return {r['status']:r for r in rows if r['method']==method and r['order']==order}
    fits = select('lattice',1)
    assert set(fits) == {'ok','no_editable_groups','pending_condition'}
    assert sum(r['status_count'] for r in fits.values()) == 3
    assert fits['ok']['fresh_r2_available'] == fits['ok']['standalone_time_available'] == 1
    assert fits['ok']['fraction_of_saved'] == .5
    assert 'saturates_full_grid' in select('shapiq_fsii_sampled',1)
    assert 'rank_deficient' in select('shapiq_fsii_sampled',2)
    assert 'fewer_groups_than_order' in select('shapiq_fsii_sampled',3)


def test_all_five_runtime_panel_ranks_only_orders_where_the_sampled_fit_succeeded():
    from compare_report import runtime_targets

    job = checkpoint('ok')
    for row in job['index'].values():
        row.update(fresh_scores={'total_variation':.015},runtime_with_setup=6)
    job['index']['shapiq_fsii_sampled',2] = dict(fresh_scores={'total_variation':.03},runtime_with_setup=3)
    unavailable = dict(job,case_id='skip',index=dict(job['index']))
    unavailable['index']['shapiq_fsii_sampled',2] = dict(status='rank_deficient')
    rows = [r for r in runtime_targets([job,unavailable]) if r['panel']=='all_five'
            and r['method']=='shapiq_fsii_sampled' and r['law']=='all']
    by_threshold = {r['fresh_tv_threshold_pct']:r for r in rows}
    assert by_threshold[2]['matched_conditions'] == 1
    assert by_threshold[2]['fastest_median_including_ties']
    assert by_threshold[2]['fraction_fastest_meeting_threshold_including_ties'] == 0
    assert by_threshold[5]['fraction_fastest_meeting_threshold_including_ties'] == 1


def test_reconstruction_pairs_both_backgrounds_and_preserves_negative_r2():
    from compare_report import reconstruction_rows

    job = checkpoint('first')
    for row in job['index'].values():
        row['scores'] = dict(r2=.90)
    job['index']['lattice', 2]['fresh_scores']['r2'] = -.1
    job['donor_redraw_error'] = dict(r2=.70)
    missing = checkpoint('undefined-fit-r2')
    rows = {r['method']:r for r in reconstruction_rows([job,missing]) if r['panel']=='main'}
    assert rows['lattice']['matched_conditions'] == 1
    assert rows['lattice']['negative_fresh_r2_count'] == 1
    assert rows['lattice']['median_exact_fit_vs_fresh_r2'] == .70
    assert rows['sobol']['median_paired_fresh_r2_gain_vs_reference'] == pytest.approx(.90)
    assert rows['sobol']['median_fit_donor_r2'] == .90


def test_extended_methods_get_a_matched_ksii_panel_and_legacy_coverage_stays_accurate():
    from compare_report import SAMPLED_KSII, coverage_rows, reconstruction_rows

    job = checkpoint('first')
    job.update(group_count=3, status='complete')
    plan = dict(cases=['first'],laws=['coherent'],groupings=['position'])
    assert 'shapiq_svarm' not in {r['method'] for r in coverage_rows([job],plan)}
    for name in SAMPLED_KSII:
        job['index'][name, 2] = dict(scores=dict(r2=.9), fresh_scores=dict(r2=.8))
    rows = [r for r in reconstruction_rows([job]) if r['panel']=='sampled_ksii']
    assert {r['method'] for r in rows} == set(SAMPLED_KSII)
    assert {r['reference_method'] for r in rows} == {'shapiq_ksii'}


def test_r2_uncertainty_is_a_difference_on_the_native_r2_scale():
    from compare_report import prompt_uncertainty

    jobs = [checkpoint('first'), checkpoint('second')]
    for job in jobs:
        job['index']['lattice',2].update(scores=dict(r2=.7),fresh_scores=dict(r2=.0))
        job['index']['sobol',2].update(scores=dict(r2=.8),fresh_scores=dict(r2=-.2))
    rows = {r['metric']:r for r in prompt_uncertainty(jobs,resamples=30) if r['method']=='sobol'}
    assert rows['same_bank_r2_difference']['estimate'] == pytest.approx(.1)
    assert rows['fresh_r2_difference']['estimate'] == pytest.approx(-.2)
    assert rows['fresh_r2_difference']['ci95_high'] == pytest.approx(-.2)


def test_runtime_at_required_r2_uses_higher_scores_and_equalities():
    from compare_report import runtime_targets

    job = checkpoint('first')
    for row in job['index'].values():
        row['runtime_with_setup'] = 1.
    job['index']['lattice',2]['fresh_scores']['r2'] = .90
    results = [r for r in runtime_targets([job], 'fresh_r2') if r['panel']=='main' and r['law']=='all']
    rows = {(r['method'],r['fresh_r2_threshold']):r for r in results}
    assert rows['lattice',.90]['fraction_meeting_threshold'] == 1
    assert rows['sobol',.90]['fraction_meeting_threshold'] == 0
    assert rows['lattice',.95]['conditions_any_method_meets_threshold'] == 0


def test_r2_heatmap_uses_full_pairing_then_labels_maximum_shared_subset():
    import numpy as np
    from compare_report import matched_r2_grid

    methods = ('lattice','shapiq_ksii','shapiq_kernel')
    def case(name, values):
        return dict(case_id=name, index={(method,k):dict(scores={'r2':v},fresh_scores={'r2':v-.2})
                                         for k, entries in values.items() for method,v in entries.items()})
    a = case('a',{1:dict(zip(methods,(.4,.6,.7))),2:{'lattice':0,'shapiq_ksii':-.2}})
    b = case('b',{1:{'lattice':1,'shapiq_ksii':1},2:{'lattice':-.4,'shapiq_ksii':-.6}})
    c = case('c',{2:{'lattice':.5,'shapiq_kernel':.9}})
    cells,cols = matched_r2_grid([a,b,c],methods,[1,2,3])
    assert cols == [(1,1,False),(2,2,True),(0,0,False)]
    np.testing.assert_allclose(cells[0,:,0], [.4,.6,.7])
    np.testing.assert_allclose(cells[1,:2,1], [-.4,-.6])
    assert np.isnan(cells[:,2,1]).all() and np.isnan(cells[:,:,2]).all()
