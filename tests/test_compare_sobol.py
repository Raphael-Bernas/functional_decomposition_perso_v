import numpy as np
import pytest

from compare_sobol import sobol_coefficients, sobol_indices, sobol_predict


def test_signed_vector_components_pure_indices_and_all_order_reconstructions():
    masks = np.arange(32)
    signs = 2 * ((masks[:, None] >> np.arange(5)) & 1) - 1
    terms = np.zeros((32, 2))
    terms[0] = [3., 6.]
    terms[1] = [2., 0.]
    terms[18] = [-1., 1.]
    terms[7] = [3., -2.]
    terms[23] = [2., 2.]
    terms[31] = [-2., 3.]
    direct = [np.prod(signs[:, [j for j in range(5) if m & (1 << j)]], axis=1)
              for m in masks]
    values = np.array(direct).T @ terms
    coefficients = sobol_coefficients(values)
    np.testing.assert_array_equal(coefficients, terms)
    info = sobol_indices(coefficients)
    np.testing.assert_allclose(info['variance'], values.var(axis=0).sum())
    np.testing.assert_allclose(info['order'], np.array([0, 4, 2, 13, 8, 13]) / 40)
    np.testing.assert_allclose(info['total'][0], (4 + 13 + 8 + 13) / 40)
    np.testing.assert_allclose(info['first'][0], 4 / 40)
    token = sobol_indices(coefficients[:, 1])
    assert token['first'][0] == 0
    for order in range(1, 6):
        keep = np.array([int(m).bit_count() <= order for m in masks])
        truncated = np.array(direct)[keep].T @ terms[keep]
        np.testing.assert_array_equal(sobol_predict(coefficients, masks, order), truncated)
        np.testing.assert_array_equal(sobol_predict(coefficients, [31], order), truncated[-1:])
    pair_error = np.square(values - sobol_predict(coefficients, masks, 2)).sum(axis=1)
    triple_error = np.square(values - sobol_predict(coefficients, masks, 3)).sum(axis=1)
    assert pair_error.mean() > triple_error.mean()
    assert pair_error[-1] < triple_error[-1]


def test_constant_game_and_invalid_masks():
    values = np.full((1, 2), 3.)
    coeff = sobol_coefficients(values)
    info = sobol_indices(coeff)
    assert info['variance'] == 0
    assert np.isnan(info['subset']).all()
    np.testing.assert_array_equal(sobol_predict(coeff, [0], 5), values)
    with pytest.raises(ValueError, match='out of range'):
        sobol_predict(coeff, [-1], 0)
    with pytest.raises(ValueError, match='cube'):
        sobol_coefficients([1, 3, 5])
