"""Integration with the optional comparison dependency, including nonadditive games."""

import numpy as np
import pytest

from compare_shap import INDICES, UnidentifiableDesign, fit_shapiq

shapiq = pytest.importorskip('shapiq')


def _mask_id(masks):
    return masks @ (1 << np.arange(masks.shape[1]))


@pytest.mark.parametrize('method,index', INDICES.items())
def test_exact_vector_adapter_matches_shapiq_scalar_reference_at_every_order(method, index):
    n = 5
    values = np.random.default_rng(42).normal(size=(1 << n, 2, 2))
    exact = shapiq.ExactComputer(lambda masks: values[_mask_id(masks), 0, 1], n_players=n)
    for k in range(1, n + 1):
        called = []

        def game(masks):
            called.extend(_mask_id(masks))
            return values[_mask_id(masks)]

        support, coefficients, info = fit_shapiq(method, n, k, game)
        reference = exact(index=index, order=k)
        groups = [tuple(i for i in range(n) if mask & (1 << i)) for mask in support]
        np.testing.assert_allclose(coefficients[:, 0, 1], [reference[g] for g in groups], atol=2e-6)
        np.testing.assert_allclose(coefficients.sum(axis=0), values[-1], atol=2e-13)
        assert info['exact'] and sorted(called) == list(range(1 << n))
        if k == n:
            masks = np.arange(1 << n)
            polynomial = (masks[:, None] & support) == support
            np.testing.assert_allclose(np.einsum('st,tab->sab', polynomial, coefficients), values)


def test_sampled_fsii_uses_one_game_call_shared_across_output_coordinates():
    n, k, budget = 5, 2, 26
    calls = []
    values = np.random.default_rng(327).uniform(size=(1 << n, 3))

    def game(masks):
        calls.append(_mask_id(masks))
        return values[_mask_id(masks)]

    support, coefficients, info = fit_shapiq('shapiq_fsii', n, k, game, budget=budget, seed=3)
    assert len(calls) == 1 and len(calls[0]) == budget
    assert not info['exact'] and info['sampled_masks'] == calls[0].tolist()
    groups = [tuple(i for i in range(n) if mask & (1 << i)) for mask in support]
    for j in range(values.shape[1]):
        direct = shapiq.RegressionFSII(n=n, max_order=k, random_state=3).approximate(
            budget, lambda masks: values[_mask_id(masks), j],
        )
        np.testing.assert_allclose(coefficients[:, j], [direct[g] for g in groups], atol=2e-6)
    with pytest.raises(UnidentifiableDesign, match='at least'):
        fit_shapiq('shapiq_fsii', n, k, game, budget=5)
    assert len(calls) == 1


@pytest.mark.parametrize('method,cls', [('shapiq_kernel', shapiq.KernelSHAPIQ), ('shapiq_svarm', shapiq.SVARMIQ)])
def test_sampled_ksii_vector_matches_official_nonadditive_single_output_fits(method, cls):
    n = 6
    seed = 8
    values = np.random.default_rng(202).normal(size=(1 << n, 2, 2))
    values[:, 1, 0] = 2.
    for k in range(1, 6):
        budget = (32, 32, 61, 61, 63)[k-1]
        calls = []

        def game(masks):
            calls.append(_mask_id(masks))
            return values[calls[-1]]

        masks, coefs, info = fit_shapiq(method, n, k, game, budget=budget, seed=seed)
        assert info['coalitions'] == budget and len(calls) == 1
        assert calls[0].tolist() == info['sampled_masks']
        groups = [tuple(i for i in range(n) if mask & (1 << i)) for mask in masks]
        for recipient, channel in np.ndindex(2, 2):
            native = cls(n=n, max_order=k, index='k-SII', random_state=seed).approximate(
                budget, lambda coalitions: values[_mask_id(coalitions), recipient, channel],
            )
            np.testing.assert_allclose(coefs[:, recipient, channel], [native[g] for g in groups],
                                       rtol=2e-6, atol=2e-6, err_msg=f'{method} order {k}')


def test_kernel_rejects_an_unidentified_stage_before_querying_language_model():
    def game(_):
        pytest.fail('A rank-deficient design should not query the model')
    with pytest.raises(UnidentifiableDesign, match='degree 2'):
        fit_shapiq('shapiq_kernel', 4, 2, game, budget=8, seed=0)
