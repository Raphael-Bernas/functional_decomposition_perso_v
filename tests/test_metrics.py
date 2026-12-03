import json

import numpy as np
import pytest

import metrics
from metrics import score_reconstruction


def test_scalar_score_additive_shift_and_constant_baseline():
    actual, predicted = np.array([0., 1., 2.]), np.array([1., 1., 2.])
    baseline = score_reconstruction(actual, predicted, kind='scalar')
    shifted = score_reconstruction(actual + 24, predicted + 24, kind='scalar')
    assert baseline['r2'] == 0.5
    assert baseline['mae'] == baseline['mse'] == pytest.approx(1/3)
    assert baseline['normalized_rmse'] == pytest.approx(np.sqrt(0.5))
    for metric in ('r2', 'mae', 'pearson', 'normalized_rmse', 'explained_variance'):
        assert baseline[metric] == pytest.approx(shifted[metric])
    constant = score_reconstruction([4, 4], [3, 5], kind='scalar')
    assert constant['r2'] is constant['normalized_rmse'] is constant['pearson'] is None
    assert constant['mae'] == 1
    json.dumps(constant, allow_nan=False)


def test_probability_projection_reports_raw_error_and_support_loss():
    scores = score_reconstruction([[0.75, 0.25]], [[1.2, -0.2]], kind='probability')
    assert scores['mae'] == pytest.approx(0.45)
    assert scores['raw_negative_mass'] == pytest.approx(0.2)
    assert scores['raw_excess_mass'] == pytest.approx(0.2)
    assert scores['simplex_projection_l2'] == pytest.approx(np.sqrt(2) * 0.2)
    assert scores['raw_simplex_violation_rate'] == 1
    assert scores['projected_zero_support_rate'] == 1
    assert scores['projected_zero_support_truth_mass'] == 0.25
    assert scores['total_variation'] == 0.25
    assert scores['distribution_brier'] == 0.125
    assert scores['js_divergence_nats'] == pytest.approx((0.75 * np.log(0.75 / 0.875)
                                                        + 0.25 * np.log(2) - np.log(0.875)) / 2)
    json.dumps(scores, allow_nan=False)


def test_decisions_ignore_excluded_columns_and_report_original_target_consistency():
    scores = score_reconstruction([[9, 3, 2, 1, 0, 0.5], [8, 1, 2, 3, 4, 3]],
                                  [[9, 3, 1, 2, -1, 4], [8, 0, 2, 3, 4, 3]],
                                  kind='vector', decision_indices=[1, 2, 3, 4, 5], gold_index=5)
    assert scores['winner_agreement'] == 0.5
    assert scores['top3_overlap'] == pytest.approx(5/6)
    assert scores['original_target_score_mae'] == 1.75
    assert scores['original_target_model_winner_rate'] == 0
    assert scores['original_target_reconstructed_winner_rate'] == 0.5
    assert scores['original_target_rank_mae'] == 1.5
    assert not any('accuracy' in key for key in scores)


def test_bernoulli_event_and_malformed_probability():
    scores = score_reconstruction([0.75], [0.5], kind='probability', gold_index=0)
    assert scores['total_variation'] == 0.25
    assert scores['original_target_true_mean'] == 0.75
    with pytest.raises(ValueError, match='sum to one'):
        score_reconstruction([[0.5, 0.6]], [[0.2, 0.8]], kind='probability')


def test_wide_simplex_matches_sort_for_signed_outputs_and_falls_back(monkeypatch):
    rng = np.random.default_rng(42)
    long_tail = rng.normal(3e-7, 7e-7, 248_320)
    long_tail[:3] = [.81, .10, .02]
    signed = rng.uniform(-5, .03, 8192)
    peaks = np.resize([-99., 10., -12., 1e-12], 4096)
    rows = (long_tail, signed, peaks, -np.ones(4096))
    actual = [metrics._simplex(row) for row in rows]
    monkeypatch.setattr(metrics, '_active_simplex_threshold', lambda row: None)
    expected = [metrics._simplex(row) for row in rows]
    for candidate, sorted_projection in zip(actual, expected, strict=True):
        assert candidate.min() >= 0
        assert candidate.sum() == pytest.approx(1, abs=1e-12)
        np.testing.assert_allclose(candidate, sorted_projection, rtol=1e-7, atol=2e-9)
