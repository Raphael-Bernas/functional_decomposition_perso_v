import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from deletion_report import (BUDGETS, DISPLAY_CAPS, METHODS, TARGETS, diagnose, paired_cost,
                             paper_tables, report, paired_intervals, top3_overlap)


def test_diagnose_sparse_deleted_pair_and_audit_only_targets():
    retained = np.arange(256)
    pair = ((retained & 3) == 0).astype(float)
    y = np.column_stack((.3 + .2 * pair, .7 - .2 * pair))
    stats, display, targets = diagnose(y, y, retained, "removed", compact=True)
    assert stats["nonzero"] == stats["nonzero_at_1e_9"] == 1
    assert np.isnan(stats["top3_order2"])  # Only one nonzero pair, no unique top three.
    assert all(r["first_passing_terms"] == 1 for r in targets if r["basis"] == "removed")
    assert all(r["score"] == pytest.approx(1) for r in display if r["basis"] == "removed")
    # This alternative truth has the same validation responses, so the selected prefix sizes cannot change.
    alternative = y.copy()
    alternate_val = np.arange(64)
    alternative[64:] = .5
    template = diagnose(y, y, alternate_val, "removed", compact=True)[1]
    varied = diagnose(alternative, y, alternate_val, "removed", compact=True)[1]
    assert [r["used"] for r in template] == [r["used"] for r in varied]


def test_top3_ties_and_degenerate_truth():
    truth = np.arange(5.)
    assert top3_overlap(truth, truth) == 1
    assert top3_overlap(truth, np.zeros(5)) == pytest.approx(3 / 5)
    assert np.isnan(top3_overlap(np.ones(5), truth))


def test_paired_cost_counts_a_budget_trade_and_checks_fidelity():
    def row(case, method, score, queries, terms):
        return dict(case=case, method=method, budget=128, audit_r2=score, queries=queries, nonzero=terms)
    fits = pd.DataFrame([row("a", "centered", .81, 110, 15), row("a", "sobol", .82, 110, 36),
                         row("b", "centered", .67, 110, 15), row("b", "sobol", .82, 110, 36),
                         row("c", "centered", .85, 110, 15), row("c", "sobol", .82, 100, 36)])
    _, s = paired_cost(fits)
    r = s.iloc[0]
    assert r.paired_passages == r.fewer_terms == 3
    assert r.pareto_fidelity_within_01 == 1
    assert r.pareto_fidelity_exact == 0
    assert r.either_resource_within_01 == 2


def test_paired_bootstrap_resamples_passages_and_is_order_invariant():
    groups = []
    for case, delta in zip(("z","a","b","c"), (-.2,.1,.2,.3)):
        for cap in (128,224):
            groups.append(dict(case=case, budget=cap, method="kernel", r2_gain=delta))
            groups.append(dict(case=case, budget=cap, method="faithful", r2_gain=.0625))
    pairs = pd.DataFrame(groups)
    result = paired_intervals(pairs)
    pd.testing.assert_frame_equal(result, paired_intervals(pairs.sample(frac=1., random_state=4)))
    common = result[result.comparator == "faithful"]
    for column in ("mean_low95","mean_high95","median_low95","median_high95"):
        assert common[column].eq(.0625).all()
    contrasts = result[result.comparator == "kernel"]
    assert np.allclose(contrasts.mean_lattice_minus_comparator, .1)
    assert np.allclose(contrasts.median_lattice_minus_comparator, .15)
    assert contrasts.paired_passages.eq(4).all() and contrasts.bootstrap_passage_draws.eq(10000).all()


def test_report_covers_all_planned_fits_and_records_exclusions(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": [{"id": "c"}, {"id": "excluded"}]}))
    skip = tmp_path / "cases/excluded/deletion"
    skip.mkdir(parents=True)
    (skip / "excluded.json").write_text(json.dumps({"case": "excluded", "reason": "undefined local or validation variance"}))
    folder = tmp_path / "cases/c/deletion"
    folder.mkdir(parents=True)
    fits, displays, thresholds = [], [], []
    for method, cap in product(METHODS, BUDGETS):
        row = dict(method=method, case="c", budget=cap, seed=0)
        fits.append(dict(row, order=1, nonzero=8, nonzero_at_1e_9=8, audit_r2=.87, uniform_r2=.8,
                         local_tv=.001, queries=cap, top3_order3=np.nan, top3_order2=1.))
        if cap in (128,224):
            for basis in ("removed", "product"):
                displays.extend(dict(row, basis=basis, used=3, cap=k, score=.8) for k in DISPLAY_CAPS)
                thresholds.extend(dict(row, basis=basis, target=t, first_passing_terms=4 if t<=.8 else None)
                                  for t in TARGETS)
    for name, rows in (("fits", fits), ("displays", displays), ("targets", thresholds)):
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    out = report(tmp_path)
    assert json.loads((out / "counts.json").read_text())["exclusions"] == {"excluded":"undefined local or validation variance"}
    stats = pd.read_csv(out / "paper_summary.csv")
    assert len(stats) == len(METHODS)*len(BUDGETS) and stats.sd_r2.isna().all()
    pairs = pd.read_csv(out / "common_basis_paired_targets.csv")
    assert pairs[pairs.target == .9].neither_reached.eq(1).all()
    assert "Faithful Shapley" in (out / "publication_reconstruction.md").read_text()
    assert "ProxySHAP" not in (out / "publication_resources.md").read_text()
    proxy = pd.DataFrame([dict(case="c", method="proxyshap", budget=b, score=.91,
                               queries=b, native_nonzero=8) for b in BUDGETS])
    (tmp_path / "proxyshap").mkdir()
    proxy.to_csv(tmp_path / "proxyshap/fits.csv", index=False)
    paper_tables(tmp_path)
    assert "ProxySHAP" in (out / "publication_resources.md").read_text()
    ps = pd.read_csv(out / "publication_paired_cost_to_90.csv")
    pr = ps[ps.method == "proxyshap"].iloc[0]
    intervals = pd.read_csv(out / "publication_paired_r2_intervals.csv")
    assert len(intervals[intervals.comparator == "proxyshap"]) == len(BUDGETS)
    assert intervals.mean_low95.isna().all()  # A single passage cannot quantify sampling uncertainty.
    assert pr.only_other_reached == 1 and pr.both_reached == 0
    proxy.iloc[:-1].to_csv(tmp_path / "proxyshap/fits.csv", index=False)
    with pytest.raises(ValueError, match="every eligible"):
        paper_tables(tmp_path)
    pd.DataFrame(fits[:-1]).to_csv(folder / "fits.csv", index=False)
    with pytest.raises(ValueError, match="incomplete"):
        report(tmp_path)
