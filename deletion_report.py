"""Paired paper tables for the complete eight-position token deletion audit."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from frontier_store import save
from frontier_methods import _degrees, _product_design, product_coefficients

METHODS = ("original", "centered", "kernel", "faithful", "svarm", "sobol")
BUDGETS = (64, 96, 128, 160, 192, 224, 240, 256)
DISPLAY_CAPS = (1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 255)
TARGETS = (.50, .80, .90, .95)
RETENTION = .8
FIDELITY_MARGIN = .01


def mobius(cube):
    """Subset coefficients in retained-mask order, one vector per subset."""
    out = np.array(cube, dtype=float, copy=True, order="C")
    for bit in range(len(out).bit_length() - 1):
        block = out.reshape(-1, 2, 1 << bit, out.shape[-1])
        block[:, 1] -= block[:, 0]
    return out


@lru_cache(maxsize=4)
def geometry(d):
    masks = np.arange(1 << d)
    degree = _degrees(d)
    weights = RETENTION**degree * (1 - RETENTION)**(d - degree)
    return (degree, weights, (masks[::-1, None] & masks) == masks,
            _product_design(masks, masks, RETENTION))


def top3_overlap(truth, predicted):
    """Fraction recovered, sharing tied predicted ranks. Ambiguous true top threes are missing."""
    if len(truth) < 4:
        return np.nan
    ordered = np.argsort(truth)[::-1]
    if np.isclose(truth[ordered[2]], truth[ordered[3]], rtol=1e-8, atol=1e-10):
        return np.nan
    cutoff = np.sort(predicted)[-3]
    tied = np.isclose(predicted, cutoff, rtol=1e-8, atol=1e-10)
    larger = (predicted > cutoff) & ~tied
    membership = larger.astype(float) + tied * ((3 - larger.sum()) / tied.sum())
    return float(membership[ordered[:3]].mean())


def _nonzero(norm, relative=1e-12):
    active = norm > relative * max(1., norm.max())
    active[0] = False
    return np.flatnonzero(active)


def _prefixes(y, pred, val, weights, degree, basis, coef, design):
    """Select a prefix on paid validation responses, then score it on the full cube."""
    if not np.allclose(design @ coef, pred, rtol=1e-7, atol=1e-9):
        raise ValueError(f"{basis} change of basis did not recover the fitted predictor")
    norms = np.linalg.norm(coef, axis=1)
    ids = _nonzero(norms)
    scale = (1 - RETENTION)**(.5 * degree) if basis == "removed" else np.ones(len(y))
    ranked = ids[np.lexsort((ids, -(norms * scale)[ids]))]
    variance = weights @ np.square(y - weights @ y).sum(axis=1)
    val_y = y[val]
    val_var = np.square(val_y - val_y.mean(axis=0)).sum(axis=1).mean()
    estimate = np.broadcast_to(coef[0], y.shape).copy()
    loss_best = np.inf
    chosen = []
    for k in range(len(ranked) + 1):
        if k:
            j = ranked[k - 1]
            estimate += design[:, j, None] * coef[j]
        loss = np.square(val_y - estimate[val]).sum(axis=1).mean()
        if loss < loss_best - 1e-8 * val_var:
            loss_best = loss
            used = k
            score = 1 - weights @ np.square(y - estimate).sum(axis=1) / variance
        chosen.append((used, score))
    displays = []
    for cap in DISPLAY_CAPS:
        used, score = chosen[min(cap, len(ranked))]
        displays.append(dict(basis=basis, cap=cap, used=used, score=score))
    thresholds = []
    for target in TARGETS:
        first = next((used for used, score in chosen if score >= target), None)
        thresholds.append(dict(basis=basis, target=target, first_passing_terms=first))
    return displays, thresholds


def diagnose(y, pred, validation, native_basis, compact=False):
    """Score one already selected fit. The full truth is used only for evaluation."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    val = np.asarray(validation, dtype=int)
    if (y.ndim != 2 or y.shape != pred.shape or len(y) not in (256, 512, 1024) or
            not np.isfinite(y).all() or not np.isfinite(pred).all() or
            val.ndim != 1 or not len(val) or np.any((val < 0) | (val >= len(y)))):
        raise ValueError("Expected a complete finite 8-, 9- or 10-position game, predictor and validation positions")
    degree, weights, removed, product = geometry(len(y).bit_length() - 1)
    if weights @ np.square(y - weights @ y).sum(axis=1) <= 0:
        raise ValueError("Local R-squared is undefined for a constant game")
    deletion_coef = mobius(pred[::-1])
    truth_norm = np.linalg.norm(mobius(y[::-1]), axis=1)
    pred_norm = np.linalg.norm(deletion_coef, axis=1)
    scalars = {}
    for order in (2, 3):
        which = degree == order
        scalars[f"top3_order{order}"] = top3_overlap(truth_norm[which], pred_norm[which])
    coefs = {"removed": deletion_coef}
    if native_basis == "product" or compact:
        coefs["product"] = product_coefficients(pred, RETENTION)
    if native_basis == "retained":
        coefs["retained"] = mobius(pred)
    if native_basis not in coefs:
        raise ValueError(f"Unknown coefficient basis {native_basis}")
    norms = np.linalg.norm(coefs[native_basis], axis=1)
    scalars.update(native_basis=native_basis, nonzero=len(_nonzero(norms)),
                   nonzero_at_1e_9=len(_nonzero(norms, 1e-9)))
    displays, thresholds = [], []
    if compact:
        for basis, design in (("removed", removed), ("product", product)):
            display, targets = _prefixes(y, pred, val, weights, degree, basis, coefs[basis], design)
            displays.extend(display)
            thresholds.extend(targets)
    return scalars, displays, thresholds


def _summaries(fits):
    return fits.groupby(["budget", "method"], sort=True).agg(
        passages=("case", "size"), mean_r2=("audit_r2", "mean"), sd_r2=("audit_r2", "std"),
        median_r2=("audit_r2", "median"), lower_quartile_r2=("audit_r2", lambda v: v.quantile(.25)),
        upper_quartile_r2=("audit_r2", lambda v: v.quantile(.75)), mean_queries=("queries", "mean"),
        sd_queries=("queries", "std"), median_queries=("queries", "median"),
        mean_terms=("nonzero", "mean"), sd_terms=("nonzero", "std"), median_terms=("nonzero", "median"),
        median_terms_at_1e_9=("nonzero_at_1e_9", "median"), median_order=("order", "median"),
        mean_uniform_r2=("uniform_r2", "mean"), median_half_l1=("local_tv", "median")).reset_index()


def paired_cost(fits):
    """Positive savings favor centered; strictly smaller in one resource and weakly smaller in both is Pareto."""
    columns = ["audit_r2", "queries", "nonzero"]
    others = fits[fits.method != "centered"]
    lattice = fits[fits.method == "centered"][["case", "budget", *columns]]
    pairs = others.merge(lattice, on=["case", "budget"], suffixes=("_other", "_lattice"),
                         validate="many_to_one")
    pairs["r2_gain"] = pairs.audit_r2_lattice - pairs.audit_r2_other
    pairs["query_saving"] = pairs.queries_other - pairs.queries_lattice
    pairs["term_saving"] = pairs.nonzero_other - pairs.nonzero_lattice
    q, s = pairs.query_saving, pairs.term_saving
    pairs["fewer_queries"] = q > 0
    pairs["fewer_terms"] = s > 0
    pairs["either_resource_smaller"] = (q > 0) | (s > 0)
    pairs["resources_pareto"] = (q >= 0) & (s >= 0) & pairs.either_resource_smaller
    pairs["pareto_fidelity_exact"] = pairs.resources_pareto & (pairs.r2_gain >= -1e-12)
    pairs["pareto_fidelity_within_01"] = pairs.resources_pareto & (pairs.r2_gain >= -FIDELITY_MARGIN - 1e-12)
    pairs["either_resource_within_01"] = pairs.either_resource_smaller & (pairs.r2_gain >= -FIDELITY_MARGIN - 1e-12)
    flags = ["fewer_queries", "fewer_terms", "either_resource_smaller", "resources_pareto",
             "pareto_fidelity_exact", "pareto_fidelity_within_01", "either_resource_within_01"]
    summary = pairs.groupby(["budget", "method"]).agg(
        paired_passages=("case", "size"), mean_r2_gain=("r2_gain", "mean"), sd_r2_gain=("r2_gain", "std"),
        median_r2_gain=("r2_gain", "median"), median_query_saving=("query_saving", "median"),
        median_term_saving=("term_saving", "median"), **{name: (name, "sum") for name in flags}).reset_index()
    return pairs[["case", "budget", "method", "r2_gain", "query_saving", "term_saving", *flags]], summary


def paired_intervals(pairs, replicates=10000, seed=20261214):
    """Descriptive, unadjusted percentile intervals on centered minus comparator R².

    Draw whole matched passages, never individual edits. A fixed passage ordering
    and common draws make each within-model contrast reproducible.
    """
    if replicates < 2:
        raise ValueError("A bootstrap interval needs at least two resamples")
    records = []
    for (budget, method), group in pairs.groupby(["budget", "method"]):
        group = group.sort_values("case")
        if group.case.duplicated().any() or not np.isfinite(group.r2_gain).all():
            raise ValueError("Expected one finite paired R² difference per passage")
        differences = group.r2_gain.to_numpy()
        n = len(differences)
        mean_ci = median_ci = (np.nan, np.nan)
        if n >= 2:
            index = np.random.default_rng(seed).integers(n, size=(replicates, n))
            sample = differences[index]
            mean_ci = np.quantile(sample.mean(axis=1), [.025, .975])
            median_ci = np.quantile(np.median(sample, axis=1), [.025, .975])
        records.append(dict(budget=budget, comparator=method, paired_passages=n,
                            mean_lattice_minus_comparator=differences.mean(),
                            mean_low95=mean_ci[0], mean_high95=mean_ci[1],
                            median_lattice_minus_comparator=np.median(differences),
                            median_low95=median_ci[0], median_high95=median_ci[1],
                            bootstrap_passage_draws=replicates if n >= 2 else 0,
                            seed=seed, interval="descriptive unadjusted percentile"))
    return pd.DataFrame(records)


def _recovery(fits):
    recovery = fits.melt(id_vars=["case", "budget", "method"], value_vars=["top3_order2", "top3_order3"],
                         var_name="measure", value_name="fraction_recovered")
    recovery["order"] = recovery.measure.str[-1].astype(int)
    recovery["all_three"] = np.isclose(recovery.fraction_recovered, 1., rtol=0., atol=1e-10)
    summary = recovery.groupby(["budget", "method", "order"]).agg(
        attempted=("case", "size"), defined=("fraction_recovered", "count"), all_three=("all_three", "sum"),
        mean_overlap=("fraction_recovered", "mean")).reset_index()
    joined = recovery[recovery.method != "centered"].merge(
        recovery[recovery.method == "centered"][["case", "budget", "order", "fraction_recovered"]],
        on=["case", "budget", "order"], validate="many_to_one", suffixes=("_other", "_lattice"))
    delta = joined.fraction_recovered_lattice - joined.fraction_recovered_other
    joined = joined.assign(delta=delta, wins=delta > 1e-10, ties=abs(delta) <= 1e-10, losses=delta < -1e-10)
    paired = joined.groupby(["budget", "method", "order"]).agg(
        attempted=("case", "size"), jointly_defined=("delta", "count"), lattice_wins=("wins", "sum"),
        ties=("ties", "sum"), lattice_losses=("losses", "sum")).reset_index()
    return summary, paired


def _targets(fits, targets):
    """Use audit thresholds only retrospectively. All fit and prefix choices used validation."""
    cost = []
    for target in TARGETS:
        passed = fits.audit_r2 >= target
        group = fits.assign(cost=fits.queries.where(passed)).groupby(["case", "method"]).cost.min().reset_index()
        group["target"] = target
        cost.append(group)
    first = pd.concat(cost, ignore_index=True)
    costs = first.groupby(["method", "target"]).agg(attempted=("case", "size"), reached=("cost", "count"),
            median_lowest_observed_cost=("cost", "median")).reset_index()
    target_keys = ["budget", "method", "basis", "target"]
    target_summary = targets.groupby(target_keys).agg(attempted=("case", "size"),
        reached=("first_passing_terms", "count"), median_terms_if_reached=("first_passing_terms", "median")).reset_index()
    return first, costs, target_summary


def _paired_thresholds(frame, metric, group_keys):
    keys = ["case", *group_keys]
    reference = frame[frame.method == "centered"][[*keys, metric]]
    pairs = frame[frame.method != "centered"].merge(reference, on=keys, suffixes=("_other", "_lattice"),
                                                 validate="many_to_one")
    lattice, other = (pairs[f"{metric}_{side}"] for side in ("lattice", "other"))
    saving = other - lattice
    pairs = pairs.assign(saving=saving, fewer=saving > 0, same=saving == 0, more=saving < 0,
                         lattice_only=lattice.notna() & other.isna(), other_only=other.notna() & lattice.isna(),
                         neither=other.isna() & lattice.isna())
    return pairs.groupby(["method", *group_keys]).agg(attempted=("case", "size"),
        both_reached=("saving", "count"), lattice_fewer=("fewer", "sum"), equal=("same", "sum"),
        lattice_more=("more", "sum"), median_saving_among_both=("saving", "median"),
        only_lattice_reached=("lattice_only", "sum"), only_other_reached=("other_only", "sum"),
        neither_reached=("neither", "sum")).reset_index()


METHOD_LABELS = {"centered": "Lattice, intact-centered", "original": "Lattice, original",
                 "kernel": "KernelSHAP-IQ", "faithful": "Faithful Shapley", "svarm": "SVARM-IQ",
                 "sobol": "Signed Sobol–ANOVA", "proxyshap": "ProxySHAP, first order"}


def _write_text(path, body):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def _small_table(path, title, caption, headings, rows):
    lines = [f"# {title}", "", caption, "", "| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---"] + ["---:"] * (len(headings)-1)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    _write_text(path, "\n".join(lines)+"\n")


def paper_tables(run_directory):
    """Make presentation tables and coverage-aware paired cost comparisons, adding optional ProxySHAP."""
    root = Path(run_directory)
    out = root / "report"
    counts = json.loads((out / "counts.json").read_text())
    core = pd.read_csv(out / "fits.csv")
    fits = core[["case", "method", "budget", "audit_r2", "queries", "nonzero"]].copy()
    proxy_file = root / "proxyshap" / "fits.csv"
    if proxy_file.exists():
        p = pd.read_csv(proxy_file).rename(columns={"score": "audit_r2", "native_nonzero": "nonzero"})
        keys = ["case", "budget"]
        expected = pd.MultiIndex.from_frame(fits[fits.method == "centered"][keys])
        supplied = pd.MultiIndex.from_frame(p[keys])
        if (not p.method.eq("proxyshap").all() or not supplied.is_unique or
                len(expected.difference(supplied)) or len(supplied.difference(expected))):
            raise ValueError("Optional ProxySHAP must cover every eligible passage and cap exactly once")
        fits = pd.concat([fits, p[fits.columns]], ignore_index=True)
    metrics = fits[["queries", "nonzero", "audit_r2"]]
    if (not np.isfinite(metrics).all().all() or (fits.queries < 1).any() or (fits.queries > fits.budget).any()
            or (fits.nonzero < 0).any() or not np.array_equal(fits.queries, np.round(fits.queries))
            or not np.array_equal(fits.nonzero, np.round(fits.nonzero))):
        raise ValueError("Invalid resource or reconstruction metrics in the paper tables")
    group = fits.groupby(["method", "budget"])
    fidelity = group.audit_r2.agg(passages="size", mean="mean", sample_sd="std", median="median").reset_index()
    resources = group.agg(passages=("case", "size"), median_charged_inputs=("queries", "median"),
                          median_nonzero_terms=("nonzero", "median")).reset_index()
    at_target = fits.assign(cost=fits.queries.where(fits.audit_r2 >= .90)).groupby(["case","method"]).cost.min().reset_index()
    at_target["target"] = .9
    attained = at_target.groupby("method").agg(planned_eligible=("case", "size"), reached=("cost", "count"),
                                               median_inputs_if_reached=("cost", "median")).reset_index()
    paired = _paired_thresholds(at_target, "cost", ["target"])
    case_pairs, pair_resources = paired_cost(fits)
    publish = {"publication_reconstruction": fidelity, "publication_resources": resources,
               "publication_cost_to_90": attained, "publication_paired_cost_to_90": paired,
               "publication_paired_resources": pair_resources,
               "publication_paired_r2_intervals": paired_intervals(case_pairs)}
    for name, table in publish.items():
        dest = out / f"{name}.csv"
        temp = dest.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(dest)
    acc, cost = fidelity.set_index(["method","budget"]), resources.set_index(["method","budget"])
    labels, costs = [], []
    for method, name in METHOD_LABELS.items():
        if method not in set(fits.method):
            continue
        row, use = [name], [name]
        for cap in (128,224):
            a, b = acc.loc[method,cap], cost.loc[method,cap]
            sd = f"{a.sample_sd:.3f}" if np.isfinite(a.sample_sd) else "undefined"
            row.extend([f"{a['mean']:.3f} ({sd})", f"{a['median']:.3f}"])
            use.extend([f"{b.median_charged_inputs:g}", f"{b.median_nonzero_terms:g}"])
        labels.append(row)
        costs.append(use)
    n = f"{counts['scored_passages']} of {counts['planned_passages']} planned passages"
    model = counts.get("model") or "This model"
    scope = f"{model}, {n}. "
    _small_table(out / "publication_reconstruction.md", "Local reconstruction of next-token probabilities",
                 scope + "Each passage contributes one equally weighted score. SD is the sample standard deviation across passages.",
                 ["Method","128 inputs cap, mean (SD)","Median","224 inputs cap, mean (SD)","Median"], labels)
    _small_table(out / "publication_resources.md", "Evaluations and size of the fitted explanation",
                 scope + "Cells give medians. Inputs count distinct charged model sequences, including any selection queries. "
                 "Terms count numerically nonzero token subsets in the native predictor, excluding the intercept.",
                 ["Method", "128 cap, inputs", "128 cap, terms", "224 cap, inputs", "224 cap, terms"], costs)
    return out


def report(run_directory):
    root = Path(run_directory)
    manifest = json.loads((root / "manifest.json").read_text())
    cases = [rec["id"] for rec in manifest["cases"]]
    if len(set(cases)) != len(cases) or not cases:
        raise ValueError("Expected a nonempty manifest of unique cases")
    planned = cases
    exclusions = {}
    for case in planned:
        directory = root / "cases" / case / "deletion"
        if (directory / "excluded.json").is_file():
            record = json.loads((directory / "excluded.json").read_text())
            if (record.get("case") != case or record.get("reason") != "undefined local or validation variance"
                    or any((directory / (name + ".csv")).exists() for name in ("fits", "displays", "targets"))):
                raise ValueError(f"{case}: inconsistent or unrecognized exclusion")
            exclusions[case] = record["reason"]
    cases = [case for case in planned if case not in exclusions]
    if not cases:
        raise ValueError("No passages with defined reconstruction metrics")
    loaded = {}
    for name in ("fits", "displays", "targets"):
        frames = []
        for case in cases:
            frame = pd.read_csv(root / "cases" / case / "deletion" / (name + ".csv"))
            if not frame.case.eq(case).all() or not frame.seed.eq(0).all():
                raise ValueError(f"{case}/{name}: inconsistent case or seed")
            frames.append(frame)
        loaded[name] = pd.concat(frames, ignore_index=True)
    fits, displays, targets = (loaded[name] for name in ("fits", "displays", "targets"))
    budgets = BUDGETS
    methods = METHODS
    base = ["case", "method", "budget"]
    expected = pd.MultiIndex.from_product([cases, methods, budgets], names=base)
    seen = pd.MultiIndex.from_frame(fits[base])
    if not seen.is_unique or len(expected.difference(seen)) or len(seen.difference(expected)):
        raise ValueError("The fixed paper design is incomplete or contains duplicated/unplanned fits")
    if (np.any(fits.queries < 1) or np.any(fits.queries > fits.budget) or
        not np.isfinite(fits[["queries", "nonzero", "order", "audit_r2", "uniform_r2"]]).all().all()):
        raise ValueError("A fit has invalid metrics or exceeded its evaluation cap")
    for table, field, values in ((displays, "cap", DISPLAY_CAPS), (targets, "target", TARGETS)):
        cols = base + ["basis", field]
        exp = pd.MultiIndex.from_product([cases, methods, (128,224), ("removed","product"), values], names=cols)
        idx = pd.MultiIndex.from_frame(table[cols])
        if not idx.is_unique or len(exp.difference(idx)) or len(idx.difference(exp)):
            raise ValueError("Missing or repeated common-basis diagnostics")
    metadata = []
    for case in manifest["cases"]:
        cid = case["id"]
        condpath = root / "cases" / cid / "deletion" / "condition.json"
        cond = json.loads(condpath.read_text()) if condpath.exists() else {}
        native = cond.get("native", {})
        metadata.append(dict(case=cid, passage=case.get("passage_id"), task=case.get("task"),
                             d=cond.get("d"), L=cond.get("L"), excluded_reason=exclusions.get(cid),
                             unrestricted_correct=native.get("unrestricted_correct"),
                             constrained_correct=native.get("constrained_correct"),
                             gold_probability=native.get("gold_probability")))
    pairs, paired = paired_cost(fits)
    # Compare against every independent baseline on the very same passage and cap.
    baseline_pairs = pairs[pairs.method != "original"]
    joint = baseline_pairs.groupby(["case", "budget"]).agg(
        baselines=("method", "size"), raw_either_against_all=("either_resource_smaller", "all"),
        pareto_exact_against_all=("pareto_fidelity_exact", "all"),
        pareto_within_01_against_all=("pareto_fidelity_within_01", "all")).reset_index()
    recovery, paired_recovery = _recovery(fits)
    first, cost, compact = _targets(fits, targets)
    displays_summary = displays.groupby(["budget", "method", "basis", "cap"]).agg(
        passages=("case", "size"), median_terms=("used", "median"), mean_r2=("score", "mean"),
        sd_r2=("score", "std"), median_r2=("score", "median")).reset_index()
    outputs = {"passages": pd.DataFrame(metadata), "fits": fits, "paper_summary": _summaries(fits), "paired_passages": pairs,
               "paired_resource_summary": paired, "all_baselines_by_passage": joint, "common_basis_caps": displays,
               "common_basis_cap_summary": displays_summary, "common_basis_targets": targets,
               "common_basis_target_summary": compact, "common_basis_paired_targets":
                   _paired_thresholds(targets, "first_passing_terms", ["budget", "basis", "target"]),
               "cost_to_target_by_case": first, "cost_to_target": cost,
               "paired_cost_to_target": _paired_thresholds(first, "cost", ["target"]),
               "top_interactions": recovery, "paired_top_interactions": paired_recovery}
    out = root / "report"
    out.mkdir(exist_ok=True)
    for name, table in outputs.items():
        dest = out / (name + ".csv")
        tmp = dest.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(dest)
    protocol = json.loads((root / "protocol.json").read_text()) if (root / "protocol.json").exists() else {}
    save(out / "counts.json", dict(model=protocol.get("model"), revision=protocol.get("revision"),
                                  manifest_sha256=manifest.get("sha256"), primary_statistic="mean",
                                  descriptive_spread="sample standard deviation across passages",
                                  paired_r2_margin=FIDELITY_MARGIN, planned_passages=len(planned), scored_passages=len(cases),
                                  exclusions=exclusions, fits=len(fits), expected_fits_per_valid_passage=len(methods)*len(budgets),
                                  common_basis_caps=len(displays), common_basis_targets=len(targets)))
    return paper_tables(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(report(parser.parse_args().run_directory))
