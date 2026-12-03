"""Held-out reconstruction metrics for a single prompt's chosen output function."""

from operator import index

import numpy as np


PROBABILITY_TOLERANCE = 2e-5
LOG_FLOOR = 1e-12
SIMPLEX_ACTIVE_SET_WIDTH = 4096


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def _regression(truth, prediction):
    truth_mean = truth.mean(axis=0, dtype=np.float64)
    prediction_mean = prediction.mean(axis=0, dtype=np.float64)
    centered_truth = truth - truth_mean
    centered_prediction = prediction - prediction_mean
    truth_energy = np.einsum('ij,ij->j', centered_truth, centered_truth)
    prediction_energy = np.einsum('ij,ij->j', centered_prediction, centered_prediction)
    covariance = np.einsum('ij,ij->j', centered_truth, centered_prediction)
    denominator = np.sqrt(truth_energy * prediction_energy)
    valid = denominator > 0
    channel_pearson = np.mean(covariance[valid] / denominator[valid]) if valid.any() else None
    truth_offsets = truth_mean - truth_mean.mean()
    prediction_offsets = prediction_mean - prediction_mean.mean()
    n = len(truth)
    tss = truth_energy.sum()
    pooled_tss = tss + n * (truth_offsets @ truth_offsets)
    pooled_pss = prediction_energy.sum() + n * (prediction_offsets @ prediction_offsets)
    pooled_cov = covariance.sum() + n * (truth_offsets @ prediction_offsets)
    pearson = _ratio(pooled_cov, np.sqrt(pooled_tss * pooled_pss))
    baseline_mae = np.mean(np.abs(centered_truth, out=centered_truth))
    del centered_truth, centered_prediction

    errors = np.subtract(prediction, truth, dtype=np.float64)
    squared_l2 = np.einsum('ij,ij->i', errors, errors)
    sse = squared_l2.sum()
    mse = sse / errors.size
    mean_error = errors.mean()
    mean_bias_energy = np.sum((prediction_mean - truth_mean) ** 2)
    np.abs(errors, out=errors)
    mae, maximum = errors.mean(), errors.max()
    median, p95 = np.percentile(errors, [50, 95], overwrite_input=True)
    return {
        'r2': 1 - sse / tss if tss > 0 else None,
        'explained_variance': 1 - max(0, sse - n * mean_bias_energy) / tss if tss > 0 else None,
        'mse': mse, 'rmse': np.sqrt(mse), 'mae': mae,
        'mean_l1': mae * truth.shape[1], 'mean_l2': np.sqrt(squared_l2).mean(),
        'vector_mse': squared_l2.mean(), 'mean_error': mean_error,
        'max_abs_error': maximum, 'median_abs_error': median, 'p95_abs_error': p95,
        'normalized_rmse': _ratio(np.sqrt(sse), np.sqrt(tss)),
        'normalized_mae': _ratio(mae, baseline_mae),
        'relative_l2_error': _ratio(np.sqrt(sse), np.sqrt(tss + n * (truth_mean @ truth_mean))),
        'pearson': np.clip(pearson, -1, 1) if pearson is not None else None,
        'mean_channel_pearson': np.clip(channel_pearson, -1, 1) if channel_pearson is not None else None,
    }


def _active_simplex_threshold(centered):
    # The maximum coordinate is zero. Its projected mass cannot exceed one,
    # so coordinates at or below -1 never belong to the positive support.
    active = centered[centered > -1]
    for _ in range(12):
        threshold = (active.sum() - 1) / active.size
        keep = active > threshold
        if keep.all():
            return threshold
        # Removing entries below the threshold can only raise it.
        active = active[keep]
    return None


def _simplex(row):
    """Euclidean projection onto nonnegative coordinates summing to one."""
    if row.min() >= 0 and abs(row.sum() - 1) <= 1e-12:
        return row
    centered = row - row.max()
    threshold = _active_simplex_threshold(centered) if len(row) >= SIMPLEX_ACTIVE_SET_WIDTH else None
    if threshold is None:
        ordered = np.sort(centered)[::-1]
        thresholds = (ordered.cumsum() - 1) / np.arange(1, len(row) + 1)
        threshold = thresholds[np.count_nonzero(ordered > thresholds) - 1]
    projected = np.maximum(centered - threshold, 0)
    return projected / projected.sum()


def _probabilities(truth, prediction):
    totals = np.zeros(13)
    support_lost = 0
    for actual, reconstructed in zip(truth, prediction):
        actual = np.asarray(actual, dtype=np.float64)
        reconstructed = np.asarray(reconstructed, dtype=np.float64)
        if actual.size == 1:
            actual = np.array([actual[0], 1 - actual[0]])
            reconstructed = np.array([reconstructed[0], 1 - reconstructed[0]])
        if actual.min() < -PROBABILITY_TOLERANCE or abs(actual.sum() - 1) > PROBABILITY_TOLERANCE:
            raise ValueError('probability truth must be nonnegative and sum to one per row')
        p = np.maximum(actual, 0)
        p /= p.sum()
        q = _simplex(reconstructed)
        residual = p - q
        mixture = (p + q) / 2
        log_p = np.log(np.where(p > 0, p, 1))
        log_q = np.log(np.where(q > 0, q, 1))
        log_mix = np.log(np.where(mixture > 0, mixture, 1))
        cross_entropy = -(p @ np.log(np.maximum(q, LOG_FLOOR)))
        js = max(0, (p @ (log_p - log_mix) + q @ (log_q - log_mix)) / 2)
        hellinger = np.linalg.norm(np.sqrt(p) - np.sqrt(q)) / np.sqrt(2)
        negative_mass = -np.minimum(reconstructed, 0).sum()
        excess_mass = np.maximum(reconstructed - 1, 0).sum()
        mass_error = abs(reconstructed.sum() - 1)
        lost = p[q == 0].sum()
        support_lost += lost > 0
        totals += (
            js, np.sqrt(js), max(0, (p @ log_p) + cross_entropy),
            hellinger, np.abs(residual).sum() / 2, residual @ residual, cross_entropy,
            negative_mass, excess_mass, mass_error, np.linalg.norm(reconstructed - q),
            negative_mass > PROBABILITY_TOLERANCE or mass_error > PROBABILITY_TOLERANCE, lost,
        )
    keys = (
        'js_divergence_nats', 'js_distance', 'kl_true_to_projected_floored_nats',
        'hellinger', 'total_variation', 'distribution_brier', 'cross_entropy_floored_nats',
        'raw_negative_mass', 'raw_excess_mass', 'raw_mass_error', 'simplex_projection_l2',
        'raw_simplex_violation_rate', 'projected_zero_support_truth_mass',
    )
    return dict(zip(keys, totals / len(truth))) | {
        'projected_zero_support_rate': support_lost / len(truth),
        'kl_probability_floor': LOG_FLOOR,
    }


def _top_set(row, k):
    if k == row.size:
        return np.arange(k)
    threshold = np.partition(row, row.size - k)[row.size - k]
    above = np.flatnonzero(row > threshold)
    tied = np.flatnonzero(row == threshold)[:k - above.size]
    return np.concatenate((above, tied))


def _decisions(truth, prediction, indices, gold_index):
    scores = {}
    width = truth.shape[1]
    if indices is not None:
        indices = np.asarray([index(value) for value in indices], dtype=np.intp)
        if not len(indices) or len(set(indices)) != len(indices) or np.any((indices < 0) | (indices >= width)):
            raise ValueError('decision_indices must be distinct valid output columns')
        actual, reconstructed = truth[:, indices], prediction[:, indices]
    else:
        actual, reconstructed = truth, prediction
    if actual.shape[1] > 1:
        raw_winner, reconstructed_winner = actual.argmax(axis=1), reconstructed.argmax(axis=1)
        scores['winner_agreement'] = np.mean(raw_winner == reconstructed_winner)
        for k in (3, 5):
            if actual.shape[1] > k:
                scores[f'top{k}_overlap'] = np.mean([
                    np.intersect1d(_top_set(a, k), _top_set(b, k), assume_unique=True).size / k
                    for a, b in zip(actual, reconstructed)
                ])
    if gold_index is None:
        return scores
    gold_index = index(gold_index)
    if not 0 <= gold_index < width:
        raise ValueError('gold_index must be a valid output column')
    scores.update(
        original_target_true_mean=truth[:, gold_index].mean(dtype=np.float64),
        original_target_reconstructed_mean=prediction[:, gold_index].mean(dtype=np.float64),
        original_target_score_mae=np.mean(np.abs(np.subtract(prediction[:, gold_index], truth[:, gold_index],
                                                             dtype=np.float64))),
    )
    decision_gold = gold_index if indices is None else next((i for i, j in enumerate(indices) if j == gold_index), None)
    if actual.shape[1] > 1 and decision_gold is not None:
        def rank(values):
            gold = values[:, decision_gold, None]
            return 1 + np.sum(values > gold, axis=1) + np.sum(values[:, :decision_gold] == gold, axis=1)

        scores.update(
            original_target_model_winner_rate=np.mean(raw_winner == decision_gold),
            original_target_reconstructed_winner_rate=np.mean(reconstructed_winner == decision_gold),
            original_target_rank_mae=np.mean(np.abs(rank(actual) - rank(reconstructed))),
        )
    return scores


def score_reconstruction(truth, prediction, *, kind, decision_indices=None, gold_index=None):
    """Compare [held-out rows, output coordinates] arrays or 1-D scalar outputs.

    R² uses the held-out mean of each channel as its baseline. RMSE and MAE
    average coordinates while vector MSE and mean L1 sum coordinates per row.
    Probability metrics use the projected prediction. Regression and ranking
    metrics use raw output values. Ranking requires multiple decision columns.
    Original-target diagnostics compare the original question's target column
    across edited rows. Ground-truth task accuracy is measured on the intact prompt.
    """
    if kind not in ('probability', 'vector', 'scalar'):
        raise ValueError(f'unknown metric kind {kind!r}')
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.ndim not in (1, 2) or truth.shape != prediction.shape or not truth.size:
        raise ValueError('truth and prediction must share a nonempty 1-D or 2-D shape')
    if any(v.dtype.kind not in 'buif' or not np.isfinite(v).all() for v in (truth, prediction)):
        raise ValueError('truth and prediction must be finite real numbers')
    if truth.ndim == 1:
        truth, prediction = truth[:, None], prediction[:, None]
    if kind == 'scalar' and truth.shape[1] != 1:
        raise ValueError('scalar outputs must have one column')
    scores = _regression(truth, prediction)
    if kind == 'probability':
        scores.update(_probabilities(truth, prediction))
    scores.update(_decisions(truth, prediction, decision_indices, gold_index))
    return {key: float(value) if value is not None and np.isfinite(value) else None
            for key, value in scores.items()}
