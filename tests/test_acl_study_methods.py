import json
from math import prod

import numpy as np
import pytest

from acl_study_methods import (
    LIVE_METHODS,
    REPLAY_METHODS,
    analyze_case,
    fit_method,
    raw_structure,
    _split,
)


@pytest.mark.parametrize(
    "shape,expected",
    [
        ((3,) * 6, (9, 12, 708)),
        ((2,) * 6, (8, 12, 44)),
        ((2,) * 4, (2, 4, 10)),
        ((2, 3, 2, 3), (6, 12, 18)),
    ],
)
def test_fresh_references_and_balanced_marginals(shape, expected):
    groups = _split(shape, 423521)
    assert tuple(map(len, groups)) == expected
    assert len(set(np.concatenate(groups))) == prod(shape)
    for group in groups[:2]:
        rows = np.stack(np.unravel_index(group, shape), axis=1)
        for j, q in enumerate(shape):
            np.testing.assert_array_equal(np.bincount(rows[:, j], minlength=q), len(group) // q)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
def test_exact_raw_order_on_pure_interactions(order):
    shape = (2,) * 6
    cells = np.stack(np.indices(shape), axis=-1)
    table = np.prod(1.0 - 2 * cells[..., :order], axis=-1) + 2.7
    truth = raw_structure(table, shape)
    np.testing.assert_allclose(truth["raw_order_shares"], np.eye(7)[order], atol=1e-14)
    assert truth["raw_high_order_fraction"] == pytest.approx(float(order >= 3))
    assert np.argmax(truth["raw_term_energy"]) == 2**order - 1
    assert raw_structure(np.full(shape, 0.1), shape)["raw_order_shares"] == [None] * 7


def test_cold_lattice_accounting_signed_effect_and_no_model_lookup_for_audit():
    shape = (3,) * 6
    grids = np.indices(shape)
    raw = (0.2 + 0.013 * np.sum(grids, axis=0)).ravel()
    calls = []

    def evaluate(ids):
        calls.extend(ids.tolist())
        return raw[ids]

    p, stats = fit_method("lattice", shape, evaluate, 319)
    assert stats["status"] == "epsilon" and stats["max_order"] == 1 and stats["paid_terms"] == 6
    assert len(calls) == len(set(calls)) == stats["unique_inputs"] < len(raw)
    assert sorted(calls) == stats["raw_ids"]
    result = analyze_case(
        {"shape": shape, "panel": "grammar", "gold_groups": [[0]]},
        raw,
        319,
        methods=("lattice", "empirical_grid", "ridge_matched", "ridge_fixed"),
    )
    assert result["rows"][2]["unique_inputs"] == stats["unique_inputs"]
    np.testing.assert_allclose(result["rows"][0]["predictions"], p)
    np.testing.assert_allclose(result["rows"][1]["predictions"], p, atol=2e-15)
    assert result["rows"][1]["empirical_r2"] == pytest.approx(1.0)
    assert result["rows"][0]["top_signed_terms"] == []
    assert result["published_rows"] == []
    json.dumps(result, allow_nan=False)


def test_matched_and_fixed_ridge_predictions_do_not_use_unpaid_data():
    shape = (2,) * 6
    raw = np.random.default_rng(42).uniform(size=prod(shape))
    for method in ("ridge_matched", "ridge_fixed"):
        out, info = fit_method(method, shape, lambda ix: raw[ix], 8, budget=13)
        allowed = set(info["raw_ids"])
        other = raw.copy()
        other[list(set(range(len(raw))) - allowed)] = -1000
        pred, stats = fit_method(method, shape, lambda ix: other[ix], 8, budget=13)
        np.testing.assert_array_equal(out, pred)
        assert stats["unique_inputs"] == (13 if method == "ridge_matched" else 21)


def test_complementary_inversion_and_cached_exactness():
    shape = (2,) * 4
    raw = np.random.default_rng(24).normal(size=16)
    r = analyze_case(
        {"shape": shape, "panel": "published"},
        raw,
        4,
        methods=("lattice", "ridge_matched", "empirical_grid"),
    )
    assert set(r["donor_ids"]).isdisjoint(r["recipient_ids"]) and r["fresh_donor_count"] == 10
    for fit in r["published_rows"]:
        assert fit["donor_ids"] == fit["recipient_ids"]
        ix = fit["raw_ids"]
        np.testing.assert_array_equal(np.array(fit["raw_prediction_cached"])[ix], raw[ix])
    np.testing.assert_allclose(r["published_rows"][-1]["raw_prediction"], raw, atol=3e-15)
    p, info = fit_method("empirical_grid", shape, lambda i: raw[i], 4)
    assert p.shape == (16, 4) and info["unique_inputs"] <= 16


def test_all_paired_kernel_orders_and_reconstruction_on_held_out_donor_game():
    pytest.importorskip("shapiq")
    shape = (2,) * 6
    g = np.indices(shape)
    raw = (0.15 + 0.01 * g.sum(axis=0) + 0.1 * g[0] * g[3]).ravel()
    result = analyze_case({"shape": shape, "panel": "qa"}, raw, 17)
    rows = result["rows"]
    assert [r["method"] for r in rows] == list(REPLAY_METHODS)
    assert set(REPLAY_METHODS) - set(LIVE_METHODS) == {
        "lattice_no_cutoff",
        "lattice_tight",
        "kernel6",
    }
    records = {r["method"]: r for r in rows}
    assert records["lattice_no_cutoff"]["reference_cutoff"] is False
    assert records["lattice_no_cutoff"]["epsilon"] == 0.05
    assert records["lattice_tight"]["reference_cutoff"] is True
    assert records["lattice_tight"]["epsilon"] == 0.01
    for row in rows:
        assert row["request_batches"] >= 1 or row["status"] == "unidentifiable"
        if row["method"] in ("kernel4", "kernel5", "empirical_grid"):
            assert row["empirical_r2"] == pytest.approx(1.0, abs=1e-7)
    assert result["truth"]["raw_high_order_fraction"] < 1e-10
    json.dumps(result, allow_nan=False)


def test_binary_local_audit_agrees_with_true_fifth_order_and_no_leakage():
    g = np.indices((2,) * 6)
    signs = np.prod(1.0 - 2 * g[:5], axis=0)
    raw = 0.5 + 0.4 * signs
    case = {"shape": raw.shape, "panel": "planted", "gold_groups": [list(range(5))]}
    ans = analyze_case(case, raw, 84, methods=["lattice", "pair_screen", "empirical_grid"])
    assert ans["published_rows"] == []
    vals = ans["complementary_rows"]
    exact = vals[-1]
    assert exact["raw_r2"] == pytest.approx(1.0)
    # CHAR convention after restoring original slot ordering flips each chosen bit's sign at level one.
    assert ans["truth"]["raw_walsh_coefficients"][31] == pytest.approx(0.4)
    np.testing.assert_allclose(
        ans["truth"]["raw_walsh_coefficients"], exact["raw_walsh_coefficients"], atol=2e-15
    )
    assert (
        exact["common_unqueried_with_lattice"] == 0 and exact["common_unqueried_mae_method"] is None
    )
    assert exact["raw_rank_by_order"]["5"]["model_top_mask"] == 31
    assert vals[1]["unique_inputs"] < 64


@pytest.mark.parametrize("order", [1, 5, 6])
def test_sparse_all_orders_identifies_parity_with_no_degree_hint(order):
    shape = (2,) * 6
    sign = np.prod(1.0 - 2 * np.indices(shape)[:order], axis=0).ravel()
    raw = 0.51 + 0.29 * sign
    r = analyze_case(
        {"shape": shape, "panel": "planted"},
        raw,
        723,
        methods=("sparse_all_orders", "ridge_fixed", "empirical_grid"),
    )
    sparse, ridge, exact = r["rows"]
    assert sparse["raw_ids"] == ridge["raw_ids"] and sparse["unique_inputs"] == 21
    assert sparse["validation_inputs"] == 6 and sparse["raw_dictionary_size"] == 63
    assert sparse["selected_degree"] == order
    assert sparse["raw_selected_slot_masks"] == [0, 2**order - 1]
    np.testing.assert_allclose(sparse["predictions"], exact["predictions"], atol=2e-14)
    np.testing.assert_allclose(r["complementary_rows"][0]["raw_prediction"], raw, atol=2e-14)


def test_sparse_all_orders_handles_ternary_contrasts_and_constant_targets():
    shape = (3,) * 4
    cells = np.indices(shape)
    contrast = np.sqrt(1.5) * np.array([1.0, -1.0, 0.0])
    raw = (0.3 + 0.04 * np.prod(contrast[cells], axis=0)).ravel()
    pred, info = fit_method("sparse_all_orders", shape, lambda ix: raw[ix], 403)
    exact, _ = fit_method("empirical_grid", shape, lambda ix: raw[ix], 403)
    assert info["raw_dictionary_size"] == 80 and info["max_order"] == 4
    np.testing.assert_allclose(pred, exact, atol=2e-13)
    noisy = raw.copy()
    unseen = np.setdiff1d(np.arange(len(raw)), info["raw_ids"])
    noisy[unseen] += 19.0
    again, _ = fit_method("sparse_all_orders", shape, lambda ix: noisy[ix], 403)
    np.testing.assert_array_equal(pred, again)
    for y in (np.full(81, 0.4), 0.4 + 1e-14 * raw):
        x, meta = fit_method("sparse_all_orders", shape, lambda ix: y[ix], 403)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x, 0.4, atol=1e-14, rtol=0.0)
        if np.ptp(y) == 0:
            assert meta["selected_nonconstant_contrasts"] == 0


def test_complete_kernel6_is_full_order_replay_reference():
    pytest.importorskip("shapiq")
    shape = (2,) * 6
    raw = np.random.default_rng(42).normal(size=64)
    r = analyze_case({"shape": shape}, raw, 38, methods=("kernel6", "empirical_grid"))
    kernel, grid = r["rows"]
    assert kernel["status"] == "ok" and kernel["selector_budget"] == 64 and kernel["max_order"] == 6
    assert kernel["raw_ids"] == grid["raw_ids"]
    np.testing.assert_allclose(kernel["predictions"], grid["predictions"], atol=2e-6)
    assert analyze_case({"shape": (2,) * 4}, raw[:16], 38, methods=("kernel6",))["rows"] == []
