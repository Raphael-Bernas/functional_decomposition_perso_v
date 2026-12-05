import numpy as np
import pytest

from compare_game import METHODS, DonorGame, factorial_audit, fit_method, interior_score, sampled_budget, selector_bits
from compare_sobol import sobol_coefficients
from lattice import run_search


def model(rows):
    a, b = rows.T
    return np.stack((a + 3*a*b, b - 2*a*b), axis=1)


def test_within_recipient_r2_distinguishes_between_recipient_information():
    p = np.array([[.15,.85],[.25,.75]])
    truth = np.zeros((2,2,129))
    truth[:,:,0], truth[:,:,1] = p, 1-p
    predicted = np.broadcast_to(truth.mean(axis=0), truth.shape)
    stats = interior_score(truth, predicted, [1,2], 2)
    assert stats['r2'] > .9
    assert stats['within_recipient_r2'] == pytest.approx(0.)
    assert interior_score(predicted,predicted,[1,2],2)['within_recipient_r2'] is None


def test_six_group_sampling_plan_and_rank_headroom():
    assert [sampled_budget(6,k) for k in range(1,6)] == [32,36,58,61,63]


def test_donor_game_keeps_group_members_together():
    donors = np.array([[0, 0, 1], [1, 1, 0]])
    rows = np.array([[3, 5, 1], [2, 4, 9]])
    game = DonorGame(donors, rows, [(0, 2), (1,)], lambda x: x)
    values = game(selector_bits([0, 1, 2, 3], 2))
    np.testing.assert_allclose(values[1, 1], [2, .5, 9])
    np.testing.assert_allclose(values[2, 0], [.5, 5, .5])
    np.testing.assert_equal(values[3], rows)


def test_lattice_order_limit_and_reconstruction_on_coalitions():
    anchors = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    groups = [(0,), (1,)]
    def search(order):
        return run_search(anchors, groups, model, epsilon=0., max_order=order)
    first, second = search(1), search(2)
    assert first['status'] == 'order_limit' and first['support'] == [0, 1, 2]
    assert set(second['support']) == {0, 1, 2, 3}
    game = DonorGame(anchors, anchors[::-1], groups, model)
    probes = np.array([0,1,2])
    _, _, pred, _ = fit_method('lattice', 2, game, probes, search, 72)
    np.testing.assert_allclose(pred, game(selector_bits(range(4),2)))


def test_factorial_audit_cancels_main_effects_and_keeps_context_interactions():
    support = np.arange(8)
    a,b,c = selector_bits(support,3).astype(float).T
    truth = .3 + .05*a + .08*b + .1*c + .2*a*b + .04*a*b*c
    coefficients = np.array([.3,.05,.08,.2,.1,0.,0.,.04])
    for arm, native in [('lattice',coefficients), ('sobol',sobol_coefficients(truth))]:
        for mask, expected in [(3,.06), (1,.145), (7,.005)]:
            row = factorial_audit(truth, support, native, mask, arm)
            assert row['strongest_order'] == mask.bit_count()
            assert row['strongest_contrast_truth'] == pytest.approx(expected)
            assert row['strongest_contrast_pred'] == pytest.approx(expected)
            assert row['strongest_contrast_abs_error'] == pytest.approx(0.)
            assert row['strongest_contrast_sign_agreement'] == 1.
    # Omit the triple and fit the pair with the wrong sign.
    wrong = factorial_audit(truth, np.array([0,3]), np.array([.3,-.2]), 3,'shapiq_ksii')
    assert wrong['strongest_contrast_pred'] == pytest.approx(-.05)
    assert wrong['strongest_contrast_abs_error'] == pytest.approx(.11)
    assert wrong['strongest_contrast_sign_agreement'] == 0.
    # The pair contrast vanishes in a purely additive game even with large main effects.
    additive = .3 + .05*a + .08*b + .1*c
    zero = factorial_audit(additive,support,sobol_coefficients(additive),3,'sobol')
    assert zero['strongest_contrast_truth'] == pytest.approx(0.)
    assert zero['strongest_contrast_sign_agreement'] is None
    assert all(v is None for v in factorial_audit(additive,support,coefficients,0,'lattice').values())


def test_complete_condition_resume_preserves_paired_predictions():
    pytest.importorskip('shapiq')
    from compare_game import evaluate_condition
    anchors = np.array([[0,0,0], [1,1,1], [1,0,1], [1,0,0]])
    groups = [(0,), (1,), (2,)]
    def make(cold):
        def evaluate(points):
            scores = np.full((len(points),129),0.002)
            scores[:,0] += .15 * points[:,0] * points[:,1] + .2 * points[:,2]
            return scores/scores.sum(axis=1,keepdims=True)
        return evaluate, lambda:dict(model_rows=0,model_batches=0,model_seconds=0.)
    recipients = np.vstack((anchors[0], [0,1,0], [1,1,0]))
    saved = {}
    def checkpoint(row, step, total):
        saved[row['method'],row['order']] = row
    args = (anchors,recipients,anchors.copy(),groups,make,'standalone',4,90)
    result = evaluate_condition(*args,checkpoint=checkpoint)
    assert len(result['rows']) == len(saved) == 3*len(METHODS)
    assert len(result['native_audit_cube']) == 8
    for row in result['rows']:
        if row['order']==3 and row['method'] in ('shapiq_ksii', 'shapiq_fsii', 'sobol'):
            assert row['fresh_scores']['total_variation'] < 1e-6, row['method']
        if row['method']=='lattice':
            # The order cap is an upper bound. The original search can stop sooner.
            assert row['status']=='ok' and 0 <= row['fresh_scores']['total_variation'] <= 1
        if row['method'] in ('shapiq_ksii','shapiq_fsii'):
            assert row['index_rmse'] == 0
    carry = dict(list(saved.items())[::2])
    resumed = evaluate_condition(*args,completed=carry)
    for row in resumed['rows']:
        old = saved[row['method'],row['order']]
        assert row.get('scores') == old.get('scores')
        if (row['method'],row['order']) in carry:
            assert row is old
