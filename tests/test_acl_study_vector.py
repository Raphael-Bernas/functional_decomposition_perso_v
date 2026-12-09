import json
from types import SimpleNamespace

import numpy as np
import pytest

from acl_study_methods import _layout, _split, fit_method
from acl_study_vector import SHAPE, _fit, _quality, analyze_vector
from compare_shap import UnidentifiableDesign


def test_planted_trace_energy_bit_order_and_finite_donor_grid():
    pytest.importorskip("shapiq")
    layout = _layout(SHAPE)
    rows = layout[0]
    sign = np.where(rows[:, [0, 2, 5]].sum(axis=1) % 2, -1.0, 1.0)
    table = np.zeros((64, 129))
    table[:, 1] = 0.45 + 0.1 * sign
    table[:, 128] = 1 - table[:, 1]
    donor_ids, recipient_ids, fresh = _split(SHAPE, 129)
    report = analyze_vector(table, donor_ids, recipient_ids, 129)
    assert report["fresh_donor_ids"] == fresh.tolist()
    assert report["truth"]["raw_trace_variance"] == pytest.approx(0.02)
    assert report["truth"]["raw_order_shares"][3] == pytest.approx(1.0)
    assert np.argmax(report["truth"]["raw_term_energy"]) == 1 + 4 + 32
    grid = next(r for r in report["rows"] if r["method"] == "empirical_grid")
    assert grid["empirical_r2"] == pytest.approx(1.0)
    assert grid["empirical_raw_half_l1"] < 1e-14
    assert grid["empirical_tv"] < 1e-14
    assert grid["empirical_winner_agreement"] == 1.0
    assert grid["empirical_explicit_winner_agreement"] == 1.0
    assert grid["unique_inputs"] == len(set(grid["raw_ids"])) <= 64
    json.dumps(report, allow_nan=False)


def test_paired_vector_shapiq_matches_independent_scalar_component():
    shapiq = pytest.importorskip("shapiq")
    raw = np.random.default_rng(42).dirichlet(np.ones(129), size=64)
    seed = 134
    donors, recipients, _ = _split(SHAPE, seed)
    vec, meta = _fit("kernel2", raw, _layout(SHAPE), donors, recipients, seed, shapiq)
    scalar, scalar_meta = fit_method("kernel2", SHAPE, lambda ids: raw[ids, 23], seed)
    assert scalar_meta["status"] == meta["status"] == "ok"
    assert scalar_meta["raw_ids"] == meta["raw_ids"]
    np.testing.assert_allclose(vec[:, :, 23], scalar, rtol=1e-6, atol=1e-8)


def test_rank_failure_and_other_vs_explicit_decisions(monkeypatch):
    def fail(*args):
        raise UnidentifiableDesign("synthetic rank failure")

    monkeypatch.setattr("acl_study_vector.fit_sampled_ksii", fail)
    donors, recipients, _ = _split(SHAPE, 19)
    raw = np.full((64, 129), 1.0 / 129)
    pred, meta = _fit(
        "kernel2", raw, _layout(SHAPE), donors, recipients, 19, SimpleNamespace(KernelSHAPIQ=int)
    )
    assert pred is None and meta["status"] == "unidentifiable" and meta["unique_inputs"] == 0
    truth = np.zeros((1, 1, 129))
    truth[0, 0, [0, 1, 128]] = [0.3, 0.1, 0.6]
    estimate = np.zeros_like(truth)
    estimate[0, 0, [0, 1, 128]] = [0.15, -0.15, 1.0]
    q = _quality(estimate, truth)
    assert q["winner_agreement"] == q["explicit_winner_agreement"] == 1.0
    assert q["invalid_probability_fraction"] == 1.0 and q["tv"] < q["raw_half_l1"]
    estimate[0, 0, [0, 1]] = [-0.15, 0.15]
    q = _quality(estimate, truth)
    assert q["winner_agreement"] == 1.0 and q["explicit_winner_agreement"] == 0.0
    assert q["r2"] is None


def test_require_probability_laws_and_disjoint_banks():
    pytest.importorskip("shapiq")
    table = np.full((64, 129), 1 / 129)
    with pytest.raises(ValueError, match="disjoint"):
        analyze_vector(table, [0, 1], [0, 2], 7)
    table[4, 5] = 3.0
    with pytest.raises(ValueError, match="probability"):
        analyze_vector(table, [0, 1], [5, 6], 7)
