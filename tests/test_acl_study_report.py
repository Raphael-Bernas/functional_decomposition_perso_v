import json

import numpy as np
import pandas as pd
import pytest
from acl_study_report import _pairs, write_report


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def case(name, panel, family, cluster, split="test"):
    return dict(
        case_id=name,
        panel=panel,
        family=family,
        cluster=cluster,
        split=split,
        block=0,
        shape=[2] * 4,
    )


def test_empty_and_paired_partial_report(tmp_path):
    cs = [
        case("a", "grammar", "test_family", "L1"),
        case("b", "grammar", "test_family", "L2"),
        case("c", "grammar", "test_family", "L3", "calibration"),
    ]
    seed = [11, 12, 13]
    write(tmp_path / "plan.json", dict(seeds=seed, cases=cs, methods=["lattice", "kernel2"]))
    report = write_report(tmp_path)
    counts = json.loads((report / "counts.json").read_text())
    assert counts["planned_heldout_fits"] == 12 and counts["completed_case_summaries"] == 0
    assert not (report / "high_order.png").exists()
    for i, c in enumerate(cs):
        rows = []
        for k, r in enumerate(seed):
            lat = dict(
                method="lattice",
                status="epsilon",
                fresh_r2=[0.9, 0.7, 0.5][k],
                fresh_mae=0.1,
                unique_inputs=11,
                max_order=3 if not i else 1,
            )
            kernel = dict(
                method="kernel2", status="ok", fresh_r2=0.5, fresh_mae=0.15, unique_inputs=20
            )
            if i == 1 and k == 2:
                kernel.update(status="unidentifiable", fresh_r2=None)
            rows.append(dict(seed=r, rows=[lat, kernel]))
        write(
            tmp_path / "cases" / c["case_id"] / "summary.json",
            dict(
                case_id=c["case_id"],
                seeds=rows,
                truth={"raw_high_order_fraction": 0.16},
                quality={"balanced_accuracy": 0.95},
            ),
        )
    report = write_report(tmp_path)
    df = pd.read_csv(report / "paired_comparisons.csv")
    key = df.query(
        "scope=='scalar/grammar/test' and competitor=='kernel2' and metric=='fresh_r2'"
    ).set_index("stratum")
    assert (
        key.loc["all", "case_n"] == 2
        and key.loc["all", "seed_pairs"] == 5
        and key.loc["all", "cluster_n"] == 2
    )
    assert key.loc["all", "delta"] == pytest.approx(0.25)
    assert key.loc["seed0 lattice order >=3", "delta"] == pytest.approx(0.1)
    assert key.loc["seed0 lattice order >=3", "seed_pairs"] == 2 and np.isnan(
        key.loc["seed0 lattice order >=3", "ci_low"]
    )
    assert key.loc["raw high (>=.10)", "case_n"] == 2
    counts = json.loads((report / "counts.json").read_text())
    assert counts["successful_heldout_fits"] == 11
    assert (report / "high_order.png").is_file()


def test_setup_timeout_and_dimension_eligibility(tmp_path):
    report = write_report(tmp_path)
    startup = json.loads((report / "counts.json").read_text())
    assert startup["planned_cases"] is None and startup["completed_case_summaries"] == 0
    c = case("four", "published", "fgd_gap", "lexicon1")
    write(
        tmp_path / "plan.json",
        dict(seeds=[1], cases=[c], methods=["lattice", "kernel4", "kernel5", "kernel6"]),
    )
    write_report(tmp_path)
    coverage = pd.read_csv(report / "completion.csv")
    assert set(coverage.method) == {"lattice", "kernel4"}
    assert coverage.planned.sum() == 2 and coverage.missing.sum() == 2


def test_joint_regions_require_same_lexical_item_seed_depth_and_readout(tmp_path):
    cs = [case(f"f-{x}", "published", x, "fgd-1") for x in ("fgd_gap", "fgd_filled")]
    write(tmp_path / "plan.json", dict(seeds=[1], cases=cs, methods=["lattice"]))
    for c in cs:
        val = c["family"] == "fgd_gap"
        effects = [
            dict(
                context="depth3",
                method="lattice",
                readout="canonical",
                true_margin=1,
                true_pass=True,
                margin=1 if val else -1,
                **{"pass": val},
            )
        ]
        if val:
            effects.append(dict(effects[0], context="depth4"))
        write(
            tmp_path / "cases" / c["case_id"] / "summary.json",
            {"seeds": [dict(seed=1, rows=[], effects=effects)]},
        )
    report = write_report(tmp_path)
    fgd = pd.read_csv(report / "fgd_joint_summary.csv")
    assert fgd.native_contexts.tolist() == [1] and fgd.mean_agreement.tolist() == [0.0]


def test_clustering_preserves_paired_weights_and_active_seed():
    rows = []
    for cluster, items, diff in [("first", 4, 0.3), ("second", 1, -0.3)]:
        for k in range(items):
            for method, n in [("lattice", diff), ("kernel1", 0)]:
                rows.append(
                    dict(
                        case_id=f"{cluster}{k}",
                        cluster=cluster,
                        seed=1,
                        method=method,
                        status="ok",
                        panel="qa",
                        split="test",
                        family="qa1",
                        competence="intact correct",
                        discovery_order=4,
                        energy_band="undefined",
                        fresh_r2=0.6 + n,
                    )
                )
    out = pd.DataFrame(_pairs(pd.DataFrame(rows), ["fresh_r2"], cross_seed=[1, 2]))
    assert out.query("stratum=='all'").delta.item() == pytest.approx(0.0)
    assert "seed0 lattice order >=3" not in out.stratum.tolist()


def test_frozen_timing_coverage_and_real_time_fidelity(tmp_path):
    cs = [case(f"g-{i}", "planted", "parity", "o" + str(i)) for i in [1, 2]]
    # Smoke visits both per-family warm checks, first in multi, second in complement.
    write(
        tmp_path / "plan.json",
        dict(
            profile="smoke",
            seeds=[1, 2],
            timing_seeds=[1],
            cases=cs,
            methods=["lattice", "kernel2"],
            live_methods=["lattice", "kernel2"],
        ),
    )
    for i, c in enumerate(cs):
        mode = "complement" if i else "multi"
        for method, s, fit, sec in [
            ("lattice", "epsilon", 0.91, 2.0),
            ("kernel2", "ok", 0.92, 5.0),
        ]:
            record = dict(
                case_id=c["case_id"],
                mode=mode,
                seed=1,
                method=method,
                status=s,
                seconds=sec,
                forwards=2,
                tokens=16,
                physical_rows=10,
            )
            record["raw_r2" if i else "fresh_r2"] = fit
            write(tmp_path / "live" / c["case_id"] / f"1-{mode}-{method}.json", record)
    report = write_report(tmp_path)
    coverage = pd.read_csv(report / "live_coverage.csv")
    assert coverage.planned.sum() == 6 and coverage.successful.sum() == 4
    pair = pd.read_csv(report / "paired_cost_fidelity.csv").query("stratum=='all'")
    assert (
        len(pair) == 2
        and (pair.faster_within_02 == 1).all()
        and (pair.both_strictly_better == 0).all()
    )
    count = json.loads((report / "counts.json").read_text())
    assert count["planned_live_fits"] == 6 and count["completed_case_summaries"] == 0
    before = (report / "paired_cost_fidelity.csv").read_text()
    write_report(tmp_path)
    assert before == (report / "paired_cost_fidelity.csv").read_text()


def test_live_reuse_costs_time_discovery_once_and_pair_target_seeds(tmp_path):
    cases = [case(name, "grammar", "nested", name.upper()) for name in ["a", "b", "c"]]
    write(
        tmp_path / "plan.json",
        dict(profile="study", seeds=[1, 2], cases=cases, methods=["lattice"]),
    )
    for method, seconds, rows in [("lattice_union", 30.0, 10), ("all_pairs", 2.0, 4)]:
        write(
            tmp_path / "live_reuse_source" / "nested" / f"{method}.json",
            dict(
                arm=method, status="ok", seconds=seconds, source_inputs=rows, frozen_agreement=True
            ),
        )
    for cid, method, seed, sec, r2, row_count in [
        ("a", "lattice_union", 1, 2.0, 0.8, 3),
        ("a", "all_pairs", 1, 4.0, 0.7, 4),
        ("a", "lattice_union", 2, 4.0, 0.7, 3),
        ("a", "all_pairs", 2, 6.0, 0.6, 4),
        ("b", "lattice_union", 1, 2.0, 0.8, 3),
        ("b", "all_pairs", 1, 3.0, 0.7, 4),
        ("c", "lattice_union", 1, 42.0, 0.8, 50),
        ("c", "all_pairs", 2, 50.0, 0.7, 60),
    ]:
        write(
            tmp_path / "live_reuse" / cid / f"{seed}-{method}.json",
            dict(
                case_id=cid,
                method=method,
                status="ok",
                seconds=sec,
                seed=seed,
                common_r2=r2,
                unique_inputs=row_count,
            ),
        )
    report = write_report(tmp_path)
    assert len(pd.read_csv(report / "live_reuse_fits.csv")) == 8
    costs = pd.read_csv(report / "live_reuse_workload.csv").iloc[0]
    assert (costs.case_n, costs.seed_pairs, costs.total_seconds_l, costs.total_seconds_c) == (
        2,
        3,
        35.0,
        10.0,
    )
    assert (costs.total_unique_inputs_l, costs.total_unique_inputs_c) == (16, 12)
    paired = (
        pd.read_csv(report / "live_reuse_paired.csv")
        .query("stratum=='all' and metric=='seconds'")
        .iloc[0]
    )
    assert (paired.case_n, paired.cluster_n, paired.seed_pairs, paired.delta) == (2, 2, 3, -1.5)
    counts = json.loads((report / "counts.json").read_text())
    assert (
        counts["live_reuse_timed_cases"],
        counts["live_reuse_paired_cases"],
        counts["live_reuse_paired_case_seeds"],
    ) == (3, 2, 3)
    source_text = (report / "README.md").read_text()
    assert "Source discovery was timed once" in source_text and "3/3" in source_text
    write_report(tmp_path)
    assert len(pd.read_csv(report / "live_reuse_fits.csv")) == 8
