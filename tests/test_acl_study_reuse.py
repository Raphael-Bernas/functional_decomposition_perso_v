import json
from itertools import combinations

import numpy as np
import pytest

from acl_study_reuse import (
    BASE,
    LOWER,
    ROWS,
    SHAPE,
    discover_policies,
    evaluate_reuse,
    predict_reuse,
)


def _reference(raw, masks, pivot, row):
    value = 0.0
    for mask in masks:
        slots = [j for j in range(len(row)) if mask & (1 << j)]
        for size in range(len(slots) + 1):
            for subset in combinations(slots, size):
                mixed = list(pivot)
                for j in subset:
                    mixed[j] = row[j]
                value += (-1) ** (len(slots) - size) * raw[tuple(mixed)]
    return value


def test_exact_anchored_compilation_and_unique_charge():
    raw = np.random.default_rng(42).normal(size=SHAPE)
    flat = raw.ravel()
    pivot = 71
    support = BASE | LOWER[0b001011] | LOWER[0b111000]
    actual = []

    def oracle(ids):
        actual.extend(ids.tolist())
        return flat[ids]

    hat, paid = predict_reuse(support, pivot, oracle)
    assert len(actual) == len(set(actual)) == sum(2 ** s.bit_count() for s in support)
    np.testing.assert_array_equal(actual, paid)
    np.testing.assert_allclose(hat[paid], flat[paid], atol=1e-14)
    for i in [3, 10, 203, 590]:
        assert hat[i] == pytest.approx(_reference(raw, support, ROWS[pivot], ROWS[i]))
    np.testing.assert_allclose(
        predict_reuse(range(64), pivot, flat.__getitem__)[0], flat, atol=1e-12
    )
    with pytest.raises(ValueError, match="subset"):
        predict_reuse([0, 7], pivot, oracle)


def test_frozen_calibration_planted_triple_and_accounting():
    raw = 0.5 + 0.21 * np.prod(ROWS[:, :3] - 1, axis=1)
    policies = discover_policies({"src-b": raw, "src-a": raw}, prior_groups=[[0, 1, 2]])
    policies = json.loads(json.dumps(policies, allow_nan=False))
    assert policies["source_ids"] == ["src-a", "src-b"]
    arms = policies["arms"]
    assert arms["lattice_union"]["source_inputs"] == sum(
        f["source_inputs"] for f in arms["lattice_union"]["source_fits"].values()
    )
    assert set(arms["lattice_union"]["support"]) == set().union(
        *(f["support"] for f in arms["lattice_union"]["source_fits"].values())
    )
    assert 7 in arms["sparse_validated"]["support"]
    assert 7 in arms["sparse_source_capped"]["support"]
    assert arms["sparse_fixed29"]["target_inputs"] <= 29
    for name in ["sparse_validated", "sparse_source_capped"]:
        details = arms[name]["validation_by_case"]
        assert arms[name]["source_inputs"] == sum(
            r["training_inputs"] + r["validation_inputs"] + r["extra_stencil_inputs"]
            for r in details.values()
        )
    assert arms["sparse_source_capped"]["source_inputs"] <= 404
    with pytest.raises(ValueError, match="held-out"):
        evaluate_reuse(policies, "src-a", raw)
    rows = evaluate_reuse(policies, "tgt-c", 0.8 - raw, seeds=[73])
    json.dumps(rows, allow_nan=False)
    assert {r["common_n"] for r in rows} == {496}
    for r in rows:
        assert r["target_inputs"] == arms[r["method"]]["target_inputs"]
    prior = next(r for r in rows if r["method"] == "linguistic_prior")
    assert prior["fresh_donor_r2"] == pytest.approx(1.0)
    assert prior["common_r2"] == pytest.approx(1.0)
    assert prior["target_inputs"] == 33
    assert prior["fresh_donors"] == len(ROWS) - prior["recipients"] - 1
    assert arms["linguistic_prior"]["source_inputs"] == 0


def test_higher_order_lattice_removes_every_shared_measured_row_and_nulls_are_explicit():
    # A legitimate order-four support buys another 16 of the otherwise 496 distant rows.
    policies = {
        "source_ids": ["a", "b"],
        "shape": list(SHAPE),
        "arms": {
            k: {"source_inputs": 100, "support": sorted(nodes)}
            for k, nodes in [("large", BASE | LOWER[15]), ("small", BASE)]
        },
    }
    raw = np.random.default_rng(777).random(len(ROWS))
    rows = evaluate_reuse(policies, "new", raw, seeds=[3])
    assert {r["common_n"] for r in rows} == {480}
    pivot = rows[0]["pivot_id"]
    common = np.sum(ROWS != ROWS[pivot], axis=1) >= 4
    for arm in policies["arms"].values():
        _, paid = predict_reuse(arm["support"], pivot, raw.__getitem__)
        common[paid] = False
    for row in rows:
        hat, _ = predict_reuse(policies["arms"][row["method"]]["support"], pivot, raw.__getitem__)
        assert row["common_mae"] == pytest.approx(np.mean(np.abs(hat[common] - raw[common])))
    policies["arms"]["complete"] = {"source_inputs": 0, "support": list(range(64))}
    rows = evaluate_reuse(policies, "other", np.ones(len(ROWS)), seeds=[3])
    assert all(
        r["common_n"] == 0 and r["common_r2"] is None and r["common_mae"] is None for r in rows
    )
    assert all(r["raw_r2"] is None and r["raw_mae"] < 1e-12 for r in rows)
    json.dumps(rows, allow_nan=False)


def test_null_calibration_does_not_buy_spurious_sparse_terms():
    a = np.full(SHAPE, 0.2)
    policies = discover_policies({"one": a, "two": np.full(SHAPE, 0.7)}, seed=81)
    assert "linguistic_prior" not in policies["arms"]
    for key in ["sparse_validated", "sparse_fixed29", "sparse_source_capped"]:
        assert set(policies["arms"][key]["support"]) == BASE
    with pytest.raises(ValueError, match="two"):
        discover_policies({"one": a})


def test_cold_sources_and_target_match_replay_for_all_arms():
    from acl_study_reuse import time_reuse_source, time_reuse_target

    rng = np.random.default_rng(42)
    sources = {
        k: 0.3
        + 0.08 * ROWS[:, 0]
        + 0.1 * (ROWS[:, 1] == ROWS[:, 2])
        + 0.002 * rng.random(len(ROWS))
        for k in ("z", "a")
    }
    groups = [[0, 1, 2]]
    frozen = discover_policies(sources, prior_groups=groups)
    target = rng.normal(size=len(ROWS))
    offline = {row["method"]: row for row in evaluate_reuse(frozen, "held", target, seeds=[51])}
    for method, expected in frozen["arms"].items():
        queried = {k: [] for k in sources}
        events = []

        def oracle(k):
            def score(ids):
                assert events == ["sync"]
                queried[k].extend(ids)
                return sources[k][ids]

            return score

        discovery = time_reuse_source(
            method,
            {k: oracle(k) for k in sources},
            prior_groups=groups,
            synchronize=lambda: events.append("sync"),
            audit_tables={k: v + 0.25 for k, v in sources.items()},
        )
        assert events == ["sync", "sync"]
        assert discovery["arm"] == expected
        if expected["source_inputs"]:
            assert discovery["max_abs_paid_difference"] == pytest.approx(0.25)
        else:
            assert discovery["max_abs_paid_difference"] is None
        assert discovery["seconds"] >= 0
        assert discovery["raw_ids_by_case"] == {k: sorted(rows) for k, rows in queried.items()}
        assert all(len(set(rows)) == len(rows) for rows in queried.values())

        bought = []
        events.clear()

        def pay(ids):
            assert events == ["sync"]
            bought.extend(ids.tolist())
            return target[ids]

        live = time_reuse_target(
            frozen, "held", target, 51, method, pay, synchronize=lambda: events.append("sync")
        )
        assert events == ["sync", "sync"]
        assert all(live[key] == v for key, v in offline[method].items())
        changed = (ROWS != ROWS[live["pivot_id"]]) @ (1 << np.arange(6))
        assert (
            bought
            == live["raw_ids"]
            == np.flatnonzero(np.isin(changed, expected["support"])).tolist()
        )
        assert len(bought) == expected["target_inputs"]
        assert live["max_abs_paid_difference"] < 1e-12
        json.dumps(discovery, allow_nan=False)
        json.dumps(live, allow_nan=False)

    # Live scores must reflect the actual callback if operating precision or model differs.
    changed = time_reuse_target(
        frozen, "held", target, 51, "all_pairs", lambda ids: np.zeros(len(ids))
    )
    assert changed["common_mae"] != offline["all_pairs"]["common_mae"]
    assert changed["raw_mae"] == pytest.approx(np.abs(target).mean())
    assert changed["max_abs_paid_difference"] > 0
