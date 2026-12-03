import numpy as np

from run import conditions, full_vocabulary_conditions, paired_output_scores


def test_full_vocabulary_matches_all_topk_jobs_and_reuses_the_adaptive_partition_key():
    panel = dict(profile='main', laws=['coherent'], groupings=['position', 'adaptive_rebuild'])
    case = dict(conditions=conditions({'per_task': 1, 'panels': [
        panel | dict(name='primary', targets=['top5_other', 'top32_other', 'choice_probability']),
        panel | dict(name='tighter', epsilon=.01, targets=['top32_other']),
    ]}, 0))
    jobs = full_vocabulary_conditions(case)
    assert len(jobs) == 4
    lookup = {job['id']: job for job in case['conditions']}
    for job in jobs:
        assert job['target'] == 'full_probability'
        assert set(job['reference_jobs']) == ({'top5_other', 'top32_other'} if job['epsilon'] == .05
                                               else {'top32_other'})
        archived = lookup[job['reference_jobs']['top32_other']]
        for key in ('profile', 'law', 'grouping', 'epsilon', 'cutoff', 'exhaustive'):
            assert job[key] == archived[key]


def test_frozen_topk_pair_metrics_include_mass_and_rank_on_common_coordinates():
    truth = np.zeros((2, 130), dtype=np.float32)
    truth[:, 10] = (.25, .75)
    truth[:, 11] = 1 - truth[:, 10]
    prediction = truth.copy()
    prediction[:, 129] = .125
    prediction[:, 11] -= .125
    coords = [10, 11, *[i for i in range(128) if i not in (10, 11)]]
    scores = paired_output_scores({'holdout_truth': truth, 'holdout_prediction': prediction}, coords)
    five = scores['top5_other']['holdout']
    assert five['winner_agreement'] == 1
    assert five['total_variation'] == .125
    assert five['true_top1_in_frozen_list'] == 1
