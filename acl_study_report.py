"""Describe every planned case and compare only paired, finite, held-out measurements."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

SUCCESS = {"ok", "complete", "epsilon", "frontier_exhausted"}
META = ("case_id", "panel", "family", "block", "split", "cluster", "target_order")
METRICS = ("fresh_r2", "fresh_mae", "unique_inputs")


def _scalars(data):
    return {k: v for k, v in data.items() if isinstance(v, (bool, float, int, str)) or v is None}


def _load(path):
    return json.loads(path.read_text())


def _csv(dst, name, data, columns=()):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if frame.empty and len(frame.columns) == 0:
        frame = pd.DataFrame(columns=columns)
    path = dst / (name + ".csv")
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)
    return frame


def _band(value):
    if value is None or not np.isfinite(value):
        return "undefined"
    if value >= 0.10:
        return "high (>=.10)"
    return "medium [.02,.10)" if value >= 0.02 else "low (<.02)"


def _competence(case, quality):
    accuracy = quality.get("balanced_accuracy")
    if accuracy is not None and np.isfinite(accuracy):
        return "balanced accuracy >=.80" if accuracy >= 0.80 else "balanced accuracy <.80"
    correct = quality.get("intact_correct")
    if case["panel"] == "qa" and correct is not None:
        return "intact correct" if correct else "intact wrong"
    return None


def _paired_summary(pair, scope, group, competitor, metrics):
    # First match seeds, then average the same seed observations within items,
    # then average the items in a lexical/source cluster. All cluster means
    # have equal weight. No CI is reported for a single independent cluster.
    result = []
    for key in metrics:
        left, right = key + "_l", key + "_c"
        if left not in pair or right not in pair:
            continue
        d = pair[["case_id", "cluster", left, right]].copy()
        d[[left, right]] = d[[left, right]].apply(pd.to_numeric, errors="coerce")
        d = d[np.isfinite(d[left]) & np.isfinite(d[right])]
        if d.empty:
            continue
        items = d.groupby(["cluster", "case_id"])[[left, right]].mean()
        clusters = items.groupby("cluster").mean()
        a, b = clusters.to_numpy().T
        diff = a - b
        lo = hi = None
        if len(diff) > 1:
            # Fixed seed gives identical cluster draws for different metrics with
            # the same eligible cluster list. No repeated edit or seed is an IID draw.
            samples = (
                np.random.default_rng(954331)
                .choice(diff, size=(2000, len(diff)), replace=True)
                .mean(axis=1)
            )
            lo, hi = np.quantile(samples, [0.025, 0.975])
        choose_higher = key in (
            "fresh_r2",
            "raw_r2",
            "cached_raw_r2",
            "common_r2",
            "fresh_winner_agreement",
            "fresh_explicit_winner_agreement",
            "decision_agreement",
        )
        item_delta = items[left] - items[right]
        result.append(
            dict(
                scope=scope,
                stratum=group,
                competitor=competitor,
                metric=key,
                lattice=float(a.mean()),
                competitor_value=float(b.mean()),
                delta=float(diff.mean()),
                ci_low=lo,
                ci_high=hi,
                cluster_n=len(diff),
                case_n=len(items),
                seed_pairs=len(d),
                lattice_item_wins=int((item_delta > 0 if choose_higher else item_delta < 0).sum()),
                item_ties=int((item_delta == 0).sum()),
            )
        )
    return result


def _pairs(frame, metrics, *, mode="scalar", cross_seed=None, lattice="lattice"):
    if frame.empty or "method" not in frame:
        return []
    # Published replications, new published FGD, QA and generated endpoints
    # remain separately identifiable; mixed physical units are never pooled.
    sub = frame[frame.split.isin(["test", "replication"])].copy()
    if "status" in sub:
        sub = sub[sub.status.isin(SUCCESS)]
    keys = ["case_id", "seed"]
    if "context" in sub:
        keys.append("context")
    if sub.duplicated(keys + ["method"]).any():
        raise ValueError(f"Duplicate method observations in {mode}")
    focal = sub[sub.method == lattice]
    results = []
    for method, other in sub[sub.method != lattice].groupby("method"):
        available = [m for m in metrics if m in sub]
        paired = focal.merge(
            other[keys + available], on=keys, suffixes=("_l", "_c"), validate="one_to_one"
        )
        if paired.empty:
            continue
        for (panel, split), p in paired.groupby(["panel", "split"]):
            base = f"{mode}/{panel}/{split}"
            groups = [("all", p)]
            if mode in ("scalar", "live_multi", "live_complement"):
                groups.extend((f"raw {k}", v) for k, v in p.groupby("energy_band"))
                groups.extend(
                    (k, v) for k, v in p.dropna(subset=["competence"]).groupby("competence")
                )
                if "target_order" in p and panel in ("grammar", "planted"):
                    groups.extend(
                        (f"ideal order {int(k)}", v)
                        for k, v in p.dropna(subset=["target_order"]).groupby("target_order")
                    )
                if cross_seed:
                    independent = p[p.seed.isin(cross_seed[1:]) & p.discovery_order.notna()]
                    groups.extend(
                        [
                            (
                                "seed0 lattice order >=3",
                                independent[independent.discovery_order >= 3],
                            ),
                            (
                                "seed0 lattice order <3",
                                independent[independent.discovery_order < 3],
                            ),
                        ]
                    )
            if mode != "complement":
                groups.extend((f"family {k}", v) for k, v in p.groupby("family"))
            for level, values in groups:
                if len(values):
                    results.extend(_paired_summary(values, base, level, method, available))
    return results


def _collect(out, plan):
    cases = plan.get("cases", [])
    seeds = plan["seeds"]
    data = defaultdict(list)
    receipt_cache = out / "report" / "live_receipts.jsonl"
    cached = {}
    if receipt_cache.exists():
        with receipt_cache.open() as f:
            for line in f:
                r = json.loads(line)
                cached[r.get("receipt_kind", "live"), r["case_id"], r["file_name"]] = r
    new_receipts = False
    for case in cases:
        cid = case["case_id"]
        meta = {k: case.get(k) for k in META}
        file = out / "cases" / cid / "summary.json"
        entry = _load(file) if file.exists() else {}
        if entry and entry.get("case_id", cid) != cid:
            raise ValueError(f"Incorrect case identifier in {file}")
        quality = entry.get("quality", {})
        truth = entry.get("truth", {})
        fraction = truth.get("raw_high_order_fraction", truth.get("raw_order3plus_fraction"))
        meta.update(
            raw_high_order_fraction=fraction,
            energy_band=_band(fraction),
            competence=_competence(case, quality),
        )
        fits = entry.get("seeds", [])
        scout = next(
            (
                r.get("max_order")
                for fit in fits
                if fit["seed"] == seeds[0]
                for r in fit.get("rows", [])
                if r.get("method") == "lattice" and r.get("status") in SUCCESS
            ),
            None,
        )
        meta["discovery_order"] = scout
        data["case_coverage"].append(
            dict(
                meta,
                completed_summary=bool(entry),
                completed_seeds=len(fits),
                planned_seeds=len(seeds),
                **{k: v for k, v in _scalars(quality).items() if k not in meta},
            )
        )
        for degree, share in enumerate(truth.get("raw_order_shares", [])):
            data["variance_by_order"].append(dict(meta, order=degree, variance_share=share))
        for fit in fits:
            obs = dict(meta, seed=fit["seed"])
            for r in fit.get("rows", []):
                data["scalar_fits"].append({**obs, **_scalars(r)})
            for r in [*fit.get("complementary_rows", []), *fit.get("published_rows", [])]:
                data["complement_fits"].append({**obs, **_scalars(r)})
            for r in fit.get("effects", []):
                if any(r.get(k) is None for k in ("true_margin", "true_pass", "margin", "pass")):
                    continue
                data["published_effects"].append(
                    {
                        **obs,
                        **_scalars(r),
                        "absolute_error": abs(r["true_margin"] - r["margin"]),
                        "decision_agreement": int(r["pass"] == r["true_pass"]),
                    }
                )
        for r in entry.get("reuse", []):
            data["reuse_fits"].append({**meta, **_scalars(r)})
        for r in entry.get("vector", []):
            if "rows" in r:
                for rr in r["rows"]:
                    data["vector_fits"].append({**meta, "seed": r["seed"], **_scalars(rr)})
            else:
                data["vector_fits"].append({**meta, "seed": seeds[0], **_scalars(r)})
        ideal = entry.get("ideal", {})
        for field in ("rows", "complementary_rows"):
            for r in ideal.get(field, []):
                data["ideal_rule"].append(
                    {
                        **meta,
                        "seed": ideal.get("seed"),
                        "mode": field,
                        **_scalars(r),
                        "ideal_raw_high_order_fraction": ideal.get("truth", {}).get(
                            "raw_high_order_fraction"
                        ),
                        "new_qwen_inputs": 0,
                    }
                )
        streams = ["live"]
        if case["panel"] == "grammar" and case["split"] == "test":
            streams.append("live_reuse")
        for kind in streams:
            for path in sorted((out / kind / cid).glob("*.json")):
                key = kind, cid, path.name
                r = cached.get(key)
                if r is None:
                    r = dict(_load(path), receipt_kind=kind, file_name=path.name)
                    new_receipts = True
                    cached[key] = r
                if r.get("case_id", cid) != cid:
                    raise ValueError(f"Incorrect case identifier in {path}")
                if kind == "live_reuse":
                    data["live_reuse_fits"].append({**meta, **_scalars(r)})
                elif all(k in r for k in ("method", "seed", "mode")):
                    data["live_fits"].append({**meta, **_scalars(r)})
    for path in sorted((out / "live_reuse_source").glob("*/*.json")):
        rec = _load(path)
        data["live_reuse_source"].append(
            {**_scalars(rec), "family": path.parent.name, "method": rec.get("method", path.stem)}
        )
    if new_receipts:
        temp = receipt_cache.with_suffix(".tmp")
        with temp.open("w") as f:
            for r in cached.values():
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        temp.replace(receipt_cache)
    return data


def _published(effects):
    if effects.empty:
        return [], []
    observed = effects[effects.split.isin(["test", "replication"])].copy()
    stats = []
    for keys, d in observed.groupby(["family", "split", "method", "readout"]):
        item = d.groupby(["cluster", "case_id", "context"]).agg(
            agreement=("decision_agreement", "mean"),
            true_pass=("true_pass", "mean"),
            error=("absolute_error", "mean"),
        )
        mean = item.groupby(["cluster", "case_id"]).mean().groupby("cluster").mean().mean()
        stats.append(
            dict(
                zip(("family", "split", "method", "readout"), keys),
                cases=d.case_id.nunique(),
                contexts=len(item),
                clusters=d.cluster.nunique(),
                **dict(mean),
            )
        )
    fgd = observed[observed.family.isin(["fgd_gap", "fgd_filled"])]
    joint = []
    for keys, d in fgd.groupby(["cluster", "seed", "context", "method", "readout"]):
        if len(d) != 2 or set(d.family) != {"fgd_gap", "fgd_filled"}:
            continue
        passed = bool(d["pass"].all())
        actual = bool(d.true_pass.all())
        joint.append(
            dict(
                zip(("cluster", "seed", "context", "method", "readout"), keys),
                true_pass=actual,
                estimated_pass=passed,
                decision_agreement=int(actual == passed),
            )
        )
    return stats, joint


def _coverage(plan, data):
    from acl_study_methods import METHODS, ALL_KERNELS

    summary = []
    state = {
        (r["case_id"], r["seed"], r["method"]): r.get("status") or "status_missing"
        for r in data["scalar_fits"]
    }
    counts = defaultdict(Counter)
    for c in plan.get("cases", []):
        if c["split"] == "calibration":
            continue
        for method in plan.get("methods", METHODS):
            if method in ALL_KERNELS and int(method[6:]) > len(c["shape"]):
                continue
            for s in plan["seeds"]:
                counts[c["panel"], c["split"], method][
                    state.get((c["case_id"], s, method), "unobserved")
                ] += 1
    for (panel, split, method), counter in counts.items():
        n = sum(counter.values())
        summary.append(
            dict(
                panel=panel,
                split=split,
                method=method,
                planned=n,
                attempted=n - counter["unobserved"],
                completed=sum(counter[s] for s in SUCCESS),
                missing=counter["unobserved"],
                status_counts=json.dumps(counter, sort_keys=True),
            )
        )
    return summary


def _live_coverage(plan, data):
    """Account for cold-cache fits in the initial check and each prescheduled wave."""
    from acl_study_methods import METHODS

    held = [c for c in plan.get("cases", []) if c["split"] != "calibration"]
    seeds = plan.get("timing_seeds", [])
    planned = defaultdict(set)
    early = Counter()
    smoke_panels = set()
    for c in held:
        primary = "complement" if c["panel"] == "published" else "multi"
        modes = [primary] + (["complement"] if c["panel"] in ("planted", "qa") else [])
        early[c["family"]] += 1
        if early[c["family"]] <= 2:
            check_mode = (
                "complement"
                if c["panel"] == "published"
                or (early[c["family"]] == 2 and c["panel"] in ("planted", "qa"))
                else "multi"
            )
            checks = (
                ["lattice", "kernel2", "ridge_fixed"]
                if plan.get("profile") == "smoke"
                else [
                    "lattice",
                    "kernel1",
                    "kernel2",
                    "kernel3",
                    "kernel4",
                    "kernel5",
                    "ridge_matched",
                    "ridge_fixed",
                    "sparse_all_orders",
                ]
            )
            for m in checks:
                if m.startswith("kernel") and int(m[6:]) > len(c["shape"]):
                    continue
                planned[c["panel"], check_mode, m].add((c["case_id"], plan["seeds"][0]))
        if plan.get("profile") == "smoke" and (
            c["panel"] not in ("published", "qa") or c["panel"] in smoke_panels
        ):
            continue
        smoke_panels.add(c["panel"])
        for mode in modes:
            for m in plan.get("live_methods", METHODS):
                if m.startswith("kernel") and int(m[6:]) > len(c["shape"]):
                    continue
                planned[c["panel"], mode, m].update((c["case_id"], s) for s in seeds)
    seen = defaultdict(dict)
    for r in data["live_fits"]:
        seen[r["panel"], r["mode"], r["method"]][r["case_id"], r["seed"]] = r["status"]
    out = []
    for key in sorted(planned.keys() | seen.keys()):
        want = planned[key]
        have = seen[key]
        expected_observed = want & have.keys()
        out.append(
            dict(
                zip(("panel", "mode", "method"), key),
                planned=len(want),
                measured=len(expected_observed),
                unobserved=len(want) - len(expected_observed),
                unscheduled=len(have.keys() - want),
                successful=sum(have[k] in SUCCESS for k in expected_observed),
            )
        )
    return out


def _tradeoff(live, study_seeds):
    """A Pareto conclusion needs the same case, seed, mode and successful fits in both tables."""
    result = []
    if live.empty:
        return result
    for mode, metric in [("multi", "fresh_r2"), ("complement", "raw_r2")]:
        if metric not in live:
            continue
        timing = live[
            (live["mode"] == mode)
            & live.status.isin(SUCCESS)
            & live.split.isin(["test", "replication"])
        ]
        valid = timing.dropna(subset=["seconds", metric])
        focal = valid[valid.method == "lattice"]
        for method, rival in valid[valid.method != "lattice"].groupby("method"):
            both = focal.merge(
                rival[["case_id", "seed", metric, "seconds"]],
                on=["case_id", "seed"],
                suffixes=("_l", "_c"),
            )
            for (panel, split), d in both.groupby(["panel", "split"]):
                scopes = [("all", d)] + [
                    (f"raw {band}", sub) for band, sub in d.groupby("energy_band")
                ]
                scopes.append(
                    (
                        "seed0 lattice order >=3",
                        d[d.seed.isin(study_seeds[1:]) & (d.discovery_order >= 3)],
                    )
                )
                for name, sub in scopes:
                    if sub.empty:
                        continue
                    cols = ["seconds_l", "seconds_c", metric + "_l", metric + "_c"]
                    # Each case's repeated timings and reconstructions are paired before averaging.
                    item = sub.groupby(["cluster", "case_id"])[cols].mean()
                    speed = item.seconds_l < item.seconds_c
                    gap = item[metric + "_l"] - item[metric + "_c"]
                    result.append(
                        dict(
                            panel=panel,
                            split=split,
                            mode=mode,
                            score=metric,
                            stratum=name,
                            competitor=method,
                            cases=len(item),
                            clusters=sub.cluster.nunique(),
                            paired_seeds=len(sub),
                            both_strictly_better=int((speed & (gap > 0)).sum()),
                            faster_within_02=int((speed & (gap >= -0.02)).sum()),
                            faster_cases=int(speed.sum()),
                            average_delta_r2=gap.groupby("cluster").mean().mean(),
                            average_delta_seconds=(item.seconds_l - item.seconds_c)
                            .groupby("cluster")
                            .mean()
                            .mean(),
                        )
                    )
    return result


def _plot(dest, frame, name, scope, strata, metric, xlabel):
    path = dest / (name + ".png")
    # A report may be refreshed during a run. Only own generated plots are replaced.
    if frame.empty:
        path.unlink(missing_ok=True)
        return False
    candidates = frame[
        (frame.scope.str.startswith(scope + "/"))
        & frame.stratum.isin(strata)
        & (frame.metric == metric)
    ]
    candidates = candidates[
        candidates.competitor.isin(
            [
                "kernel2",
                "kernel3",
                "ridge_fixed",
                "ridge_matched",
                "sparse_all_orders",
                "sparse_validated",
                "all_pairs_triples",
            ]
        )
    ]
    if candidates.empty:
        path.unlink(missing_ok=True)
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = list(candidates.scope.unique())
    fig, axes = plt.subplots(
        len(panels),
        1,
        squeeze=False,
        figsize=(9, max(2.5, len(panels) * 2.3)),
        layout="constrained",
    )
    for ax, panel in zip(axes[:, 0], panels):
        sub = candidates[candidates.scope == panel]
        methods = list(sub.competitor.unique())
        xs = np.arange(len(strata))
        for idx, competitor in enumerate(methods):
            a = sub[sub.competitor == competitor].set_index("stratum").reindex(strata)
            offset = (idx - (len(methods) - 1) / 2) * (0.6 / len(methods))
            finite = np.isfinite(a.delta.to_numpy(float))
            ax.scatter(xs[finite] + offset, a.delta.to_numpy(float)[finite], s=22, label=competitor)
            good = a[["ci_low", "ci_high"]].notna().all(axis=1).to_numpy()
            color = ax.collections[-1].get_facecolor()[0]
            ax.vlines(
                xs[good] + offset,
                a.ci_low.to_numpy()[good],
                a.ci_high.to_numpy()[good],
                color=color,
                lw=1,
            )
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(xs, strata, fontsize=8)
        ax.set_title(panel.replace("/", " · "), fontsize=10)
        ax.set_ylabel(xlabel, fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(ncol=3, fontsize=7, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def _figures_for_use_cases(dest, reuse, effects):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not reuse.empty:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for method, d in reuse.groupby("method"):
            if method in (
                "all_pairs",
                "all_pairs_triples",
                "linguistic_prior",
                "sparse_validated",
                "lattice_union",
                "sparse_source_capped",
            ):
                ax.scatter(d.target_inputs, d.common_r2, s=20, alpha=0.7, label=method)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.set(
            xlabel="Mean model inputs per new lexicon (discovery charged separately)",
            ylabel="Common unqueried R²",
            title="One point per grammatical construction",
        )
        fig.savefig(dest / "reuse.png", dpi=150)
        plt.close(fig)
    if not effects.empty:
        fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
        x = effects.query("method=='lattice' and readout=='canonical'")
        if x.empty:
            plt.close(fig)
            return
        for key, d in x.groupby("family"):
            it = d.groupby(["case_id", "context"])[["true_margin", "margin"]].mean()
            ax.scatter(it.true_margin, it.margin, s=13, alpha=0.65, label=key)
        limits = np.array([*ax.get_xlim(), *ax.get_ylim()])
        lo = limits.min()
        hi = limits.max()
        ax.plot([lo, hi], [lo, hi], color="#444", lw=0.8, ls="--")
        ax.axhline(0, color="#888", lw=0.6)
        ax.axvline(0, color="#888", lw=0.6)
        ax.legend(frameon=False, fontsize=8)
        ax.set(
            xlabel="Measured native contrast (nats)",
            ylabel="Canonical lattice contrast (nats)",
            title="Does the lattice preserve the signed linguistic effect?",
        )
        fig.savefig(dest / "published_margins.png", dpi=150)
        plt.close(fig)


def _reuse_table(reuse):
    if reuse.empty:
        return pd.DataFrame()
    cols = [
        m
        for m in [
            "common_n",
            "common_r2",
            "common_mae",
            "target_inputs",
            "source_inputs",
            "fresh_donor_r2",
        ]
        if m in reuse
    ]
    items = (
        reuse[reuse.split == "test"]
        .groupby(["family", "method", "cluster", "case_id"])[cols]
        .mean()
        .reset_index()
    )
    rows = []
    for (f, m), g in items.groupby(["family", "method"]):
        row = dict(
            family=f,
            method=m,
            items=len(g),
            clusters=g.cluster.nunique(),
            **g.groupby("cluster")[cols].mean().mean().to_dict(),
        )
        if "source_inputs" in cols and "target_inputs" in cols:
            if g.source_inputs.nunique() > 1:
                raise ValueError(f"Inconsistent family discovery cost for {f}/{m}")
            row["observed_cumulative_inputs"] = g.target_inputs.sum() + g.source_inputs.iloc[0]
            row["amortized_inputs_at_observed_n"] = row["observed_cumulative_inputs"] / len(g)
        rows.append(row)
    return pd.DataFrame(rows)


def _live_reuse_costs(targets, sources):
    """One timed source per arm and family plus one application per common lexical case."""
    if targets.empty or sources.empty:
        return []
    valid = targets[targets.status.isin(SUCCESS) & targets.split.eq("test")].copy()
    valid = valid[np.isfinite(pd.to_numeric(valid.seconds, errors="coerce"))]
    sources = sources[sources.status.isin(SUCCESS)].set_index(["family", "method"])
    if not sources.index.is_unique:
        raise ValueError("Each method has one discovery receipt per construction")
    out = []
    for family, family_rows in valid.groupby("family"):
        focal = family_rows[family_rows.method.eq("lattice_union")]
        for method, rivals in family_rows[~family_rows.method.eq("lattice_union")].groupby(
            "method"
        ):
            methods = ["lattice_union", method]
            if not all((family, m) in sources.index for m in methods):
                continue
            keys = ["case_id", "cluster", "seed"]
            metrics = [
                col
                for col in ("seconds", "unique_inputs", "physical_rows", "forwards", "tokens")
                if col in valid
            ]
            p = focal[keys + metrics].merge(
                rivals[keys + metrics], on=keys, suffixes=("_l", "_c"), validate="one_to_one"
            )
            if p.empty:
                continue
            items = p.groupby(["case_id", "cluster"]).mean(numeric_only=True)
            row = dict(
                family=family,
                competitor=method,
                case_n=len(items),
                cluster_n=p.cluster.nunique(),
                seed_pairs=len(p),
            )
            for suffix, name in zip(("l", "c"), methods):
                src = sources.loc[(family, name)]
                row["source_frozen_agreement_" + suffix] = src.get("frozen_agreement")
                for metric in metrics:
                    col = metric + "_" + suffix
                    source_metric = "source_inputs" if metric == "unique_inputs" else metric
                    if pd.isna(src.get(source_metric)) or p[col].isna().any():
                        continue
                    row["source_" + col] = src[source_metric]
                    row["targets_" + col] = items[col].sum()
                    row["total_" + col] = src[source_metric] + items[col].sum()
            if "total_seconds_l" in row and "total_seconds_c" in row:
                row["delta_total_seconds"] = row["total_seconds_l"] - row["total_seconds_c"]
                row["delta_amortized_seconds_per_target"] = row["delta_total_seconds"] / len(items)
            out.append(row)
    return out


def write_report(out):
    """Regenerate portable tables from the frozen plan and atomic case summaries."""
    out = Path(out)
    report = out / "report"
    report.mkdir(parents=True, exist_ok=True)
    with (report / ".writer.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _write_report(out, report)


def _write_report(out, report):
    if not (out / "plan.json").is_file():
        (report / "counts.json").write_text(
            json.dumps(
                dict(manifest_ready=False, planned_cases=None, completed_case_summaries=0), indent=2
            )
            + "\n"
        )
        (report / "README.md").write_text(
            "# Qwen token audit\n\nThe run stopped during setup, before the manifest was frozen. No case was scored. See the worker log and clock.\n"
        )
        return report
    plan = _load(out / "plan.json")
    data = _collect(out, plan)
    frames = {}
    for name in (
        "case_coverage",
        "variance_by_order",
        "scalar_fits",
        "complement_fits",
        "published_effects",
        "reuse_fits",
        "vector_fits",
        "live_fits",
        "live_reuse_fits",
        "live_reuse_source",
        "ideal_rule",
    ):
        frames[name] = _csv(
            report, name, data[name], ("case_id", "panel", "family", "split", "cluster")
        )
    scalar = frames["scalar_fits"]
    rankcols = [
        k
        for k in scalar
        if k.startswith(
            (
                "model_top_hit_order",
                "model_top_utility_order",
                "annotated_top_hit_order",
                "projected_fresh_r2_order",
            )
        )
    ]
    if rankcols:
        ranking = (
            scalar[scalar.split.isin(["test", "replication"])]
            .groupby(["panel", "family", "split", "method", "cluster", "case_id"])[rankcols]
            .mean()
            .groupby(["panel", "family", "split", "method", "cluster"])
            .mean()
            .groupby(["panel", "family", "split", "method"])
            .agg(["mean", "count"])
        )
        ranking.columns = ["_".join(col) for col in ranking.columns]
        ranking = ranking.reset_index()
    else:
        ranking = []
    _csv(report, "order_recovery", ranking, ("panel", "family", "split", "method"))
    live_coverage = _csv(
        report,
        "live_coverage",
        _live_coverage(plan, data),
        ("panel", "mode", "method", "planned", "measured", "unobserved"),
    )
    from acl_study_policy import calibrated_orders

    _csv(
        report,
        "calibrated_kernel",
        calibrated_orders(frames["scalar_fits"]),
        ("panel", "family", "chosen_method"),
    )
    reuse_table = _csv(
        report,
        "reuse_by_family",
        _reuse_table(frames["reuse_fits"]),
        ("family", "method", "items", "source_inputs", "target_inputs", "common_r2"),
    )
    coverage = _csv(
        report,
        "completion",
        _coverage(plan, data),
        ("method", "planned", "attempted", "completed", "missing"),
    )
    pairs = _pairs(frames["scalar_fits"], METRICS, cross_seed=plan["seeds"])
    if not frames["ideal_rule"].empty:
        for m, group in frames["ideal_rule"].groupby("mode"):
            pairs += _pairs(
                group,
                ("fresh_r2", "fresh_mae", "unique_inputs")
                if m == "rows"
                else ("raw_r2", "raw_mae", "unique_inputs"),
                mode="ideal_" + m,
            )
    pairs += _pairs(
        frames["complement_fits"],
        ("raw_r2", "raw_mae", "cached_raw_r2", "cached_raw_mae", "unique_inputs"),
        mode="complement",
    )
    pairs += _pairs(
        frames["reuse_fits"],
        ("common_r2", "common_mae", "target_inputs", "source_inputs"),
        mode="reuse",
        lattice="lattice_union",
    )
    live_reuse = frames["live_reuse_fits"]
    reuse_sources = frames["live_reuse_source"]
    reuse_pairs = _pairs(
        live_reuse,
        (
            "seconds",
            "unique_inputs",
            "physical_rows",
            "forwards",
            "tokens",
            "common_r2",
            "common_mae",
            "raw_r2",
        ),
        mode="live_reuse",
        lattice="lattice_union",
    )
    paired_reuse = _csv(
        report,
        "live_reuse_paired",
        reuse_pairs,
        ("scope", "stratum", "competitor", "metric", "delta", "case_n", "cluster_n", "seed_pairs"),
    )
    pairs.extend(reuse_pairs)
    reuse_costs = _csv(
        report,
        "live_reuse_workload",
        _live_reuse_costs(live_reuse, reuse_sources),
        ("family", "competitor", "case_n", "seed_pairs", "delta_total_seconds"),
    )
    pairs += _pairs(
        frames["vector_fits"],
        ("fresh_r2", "fresh_tv", "fresh_explicit_winner_agreement", "unique_inputs"),
        mode="vector",
    )
    live = frames["live_fits"]
    ef = frames["published_effects"]
    _csv(
        report,
        "paired_cost_fidelity",
        _tradeoff(live, plan["seeds"]),
        ("panel", "mode", "competitor", "cases", "both_strictly_better", "faster_within_02"),
    )
    if not live.empty:
        for mode, df in live.groupby("mode"):
            pairs += _pairs(
                df,
                (
                    "seconds",
                    "physical_rows",
                    "tokens",
                    "forwards",
                    "fresh_r2",
                    "fresh_mae",
                    "raw_r2",
                    "raw_mae",
                    "cached_raw_r2",
                    "cached_raw_mae",
                ),
                mode="live_" + mode,
                cross_seed=plan["seeds"],
            )
    if not ef.empty:
        for readout, df in ef.groupby("readout"):
            pairs += _pairs(
                df, ("absolute_error", "decision_agreement"), mode="linguistic_" + readout
            )
    paired = _csv(
        report,
        "paired_comparisons",
        pairs,
        ("scope", "stratum", "competitor", "metric", "delta", "case_n", "cluster_n"),
    )
    effects, joint = _published(ef)
    _csv(
        report,
        "published_decisions",
        effects,
        ("family", "split", "method", "readout", "cases", "agreement"),
    )
    combined = _csv(
        report,
        "fgd_joint_decisions",
        joint,
        (
            "cluster",
            "seed",
            "context",
            "method",
            "readout",
            "true_pass",
            "estimated_pass",
            "decision_agreement",
        ),
    )
    joint_totals = []
    if not combined.empty:
        for (method, readout), g in combined.groupby(["method", "readout"]):
            item = g.groupby(["cluster", "context"])[["decision_agreement", "true_pass"]].mean()
            joint_totals.append(
                dict(
                    method=method,
                    readout=readout,
                    items=g.cluster.nunique(),
                    native_contexts=len(item),
                    seed_contexts=len(g),
                    mean_agreement=item.groupby("cluster").mean().decision_agreement.mean(),
                    model_pass_rate=item.groupby("cluster").mean().true_pass.mean(),
                )
            )
    _csv(
        report,
        "fgd_joint_summary",
        joint_totals,
        ("method", "readout", "items", "native_contexts", "mean_agreement"),
    )
    primary = _plot(
        report,
        paired,
        "high_order",
        "scalar",
        ["raw low (<.02)", "raw medium [.02,.10)", "raw high (>=.10)"],
        "fresh_r2",
        "Lattice minus competitor R²",
    )
    timeplot = _plot(
        report,
        paired,
        "cold_timing",
        "live_multi",
        ["all"],
        "seconds",
        "Lattice minus competitor (s)",
    )
    planned = len(plan.get("cases", []))
    completed = sum(x["completed_summary"] for x in data["case_coverage"])
    headline = [
        "# Qwen token audit",
        f"Available case summaries: **{completed}/{planned}**. Coverage and failed fits appear in [completion.csv](completion.csv).",
        "Comparisons use only test cases and labeled replications. A cluster is a lexical block, published item family, or ARC source question. Paired differences match case and seed, average repetitions within item, then weight clusters equally. The 95% intervals are percentile intervals from 2,000 cluster resamples. A single cluster has no interval. Multiple strata are exploratory; missing or undefined R² values are excluded only for that metric.",
        "Raw high-order strata use the exact variance fraction at degree three and above on the entire edited-text grid. Lattice-selected strata use the first declared seed to discover groups and the other seeds for scoring. “Ideal order” belongs to the prescribed task rule. Model competence is recorded separately.",
        "R² uses recipient-centered game variance. Fresh MAE uses probability units for choices and nats for region surprisal. In paired tables a positive ΔR² favors the lattice; negative ΔMAE, Δseconds or Δinputs favors it. Kernel orders above the number of slots are ineligible. Reuse setup inputs train one family-level support and are counted once per family when amortizing. Different families and context lengths should not be pooled for model execution time.",
    ]
    if not coverage.empty:
        headline.append(
            f"Observed held-out scalar fits: **{coverage.attempted.sum()}/{coverage.planned.sum()}** planned, including **{coverage.completed.sum()}** completed algorithm returns. An exhausted frontier is retained with its observed fidelity; it need not satisfy epsilon."
        )
    grammar_targets = sum(
        c["panel"] == "grammar" and c["split"] == "test" for c in plan.get("cases", [])
    )
    usable_reuse = (
        live_reuse[live_reuse.status.isin(SUCCESS) & live_reuse.seconds.notna()]
        if not live_reuse.empty
        else live_reuse
    )
    timed_targets = usable_reuse.case_id.nunique()
    timed_pairs = pd.DataFrame(columns=["case_id", "seed"])
    if not usable_reuse.empty:
        focal = usable_reuse[usable_reuse.method.eq("lattice_union")][["case_id", "seed"]]
        rivals = usable_reuse[~usable_reuse.method.eq("lattice_union")][
            ["case_id", "seed"]
        ].drop_duplicates()
        timed_pairs = focal.merge(rivals, on=["case_id", "seed"], validate="one_to_one")
    headline.extend(
        [
            "## Transfer to unseen words",
            f"Successful marginal timings cover **{timed_targets}/{grammar_targets}** frozen held-out grammar cases. "
            f"The lattice and at least one competitor share a successful timing on **{timed_pairs.case_id.nunique()}** distinct cases "
            f"and **{len(timed_pairs)}** case–seed pairs. Each method comparison below has its own denominator. "
            "Target seconds measure applying a previously discovered support to a new lexical case. "
            "Source discovery was timed once per family and method. [Matched whole-workload costs](live_reuse_workload.csv) "
            "add that one source measurement to the sum of seed-averaged target seconds on exactly the same lexical cases and seeds. "
            "The source measurement has no replicate timing interval. [Source receipts](live_reuse_source.csv) record agreement with the frozen policy. "
            "[Replay transfer results](reuse_by_family.csv) include coverage beyond the timed subset.",
        ]
    )
    if not paired_reuse.empty:
        values = paired_reuse[paired_reuse.stratum.eq("all")]
        table = []
        for r in values[values.metric.eq("seconds")].itertuples():
            score = values[values.metric.eq("common_r2") & values.competitor.eq(r.competitor)]
            difference = (
                f"{score.iloc[0].delta:+.3f} ({int(score.iloc[0].case_n)})"
                if not score.empty
                else "—"
            )
            table.append(
                f"| {r.competitor} | {r.lattice:.3f} | {r.competitor_value:.3f} | {r.case_n} / {r.seed_pairs} | {difference} |"
            )
        if table:
            headline.append(
                "| Comparator | Lattice seconds | Comparator seconds | Time cases / seed pairs | Δ common R² (cases) |\n|---|---:|---:|---:|---:|\n"
                + "\n".join(table)
            )
            headline.append(
                "[Paired target metrics by construction, with cluster-resampled intervals](live_reuse_paired.csv)."
            )
    if not paired.empty:
        selected = paired[
            (paired.scope.str.startswith("scalar/"))
            & (paired.stratum == "all")
            & (paired.metric == "fresh_r2")
            & paired.competitor.isin(["kernel2", "ridge_matched", "sparse_all_orders"])
        ]
        if len(selected):
            headline.extend(
                [
                    "## Paired fresh-donor reconstruction",
                    "| Dataset / split | Comparator | Lattice R² | Comparator R² | Difference [95% interval] | Cases / clusters |\n|---|---|---:|---:|---:|---:|\n"
                    + "\n".join(
                        f"| {r.scope.removeprefix('scalar/')} | {r.competitor} | {r.lattice:.3f} | {r.competitor_value:.3f} | {r.delta:+.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] | {r.case_n} / {r.cluster_n} |"
                        if pd.notna(r.ci_low)
                        else f"| {r.scope.removeprefix('scalar/')} | {r.competitor} | {r.lattice:.3f} | {r.competitor_value:.3f} | {r.delta:+.3f} [insufficient clusters] | {r.case_n} / {r.cluster_n} |"
                        for r in selected.itertuples()
                    ),
                ]
            )
    if not ef.empty or not reuse_table.empty:
        _figures_for_use_cases(report, reuse_table, ef)
        if (report / "published_margins.png").exists():
            headline.append(
                "![Measured and reconstructed published linguistic effects](published_margins.png)"
            )
        if (report / "reuse.png").exists():
            headline.append(
                "![Support reused on new lexicons](reuse.png)\n\nTotal observed cost, including source measurements, is reported in [reuse_by_family.csv](reuse_by_family.csv)."
            )
    if primary:
        headline.append(
            "![Differences by independently measured interaction order](high_order.png)"
        )
    if timeplot:
        headline.append("![Paired cold-cache GPU timings](cold_timing.png)")
    headline.append(
        "The calibration-only Kernel order selector is documented in [calibrated_kernel.csv](calibrated_kernel.csv). [ideal_rule.csv](ideal_rule.csv) audits the planted rule directly at zero Qwen inference cost. [order_recovery.csv](order_recovery.csv) summarizes recovery of the annotated and strongest model interactions. The denominator in [live_coverage.csv](live_coverage.csv) is the maximum frozen eligible timing schedule. A clock-limited run intentionally leaves some waves or methods unobserved. It never credits them as successes or failures. Paired numerical wins and the descriptive .02-fidelity trade-off appear in [paired_cost_fidelity.csv](paired_cost_fidelity.csv), restricted to banks with both reconstructions and measured wall times."
    )
    headline.append(
        "See [paired_comparisons.csv](paired_comparisons.csv) for each baseline and stratum, [published_decisions.csv](published_decisions.csv) for native margins and decisions, and [fgd_joint_summary.csv](fgd_joint_summary.csv) for the original two-region conjunction. Only paired live fits enter the wall-time comparisons. The stored-response solver timings have a different meaning."
    )
    counts = dict(
        planned_cases=planned,
        completed_case_summaries=completed,
        planned_heldout_fits=int(coverage.planned.sum()) if not coverage.empty else 0,
        observed_heldout_fits=int(coverage.attempted.sum()) if not coverage.empty else 0,
        successful_heldout_fits=int(coverage.completed.sum()) if not coverage.empty else 0,
        live_fits=len(live),
        live_reuse_target_fits=len(live_reuse),
        live_reuse_timed_cases=int(timed_targets),
        live_reuse_paired_cases=int(timed_pairs.case_id.nunique()),
        live_reuse_paired_case_seeds=len(timed_pairs),
        live_reuse_source_fits=len(reuse_sources),
        live_reuse_paired_workloads=len(reuse_costs),
        planned_live_fits=int(live_coverage.planned.sum()) if not live_coverage.empty else 0,
        vector_fits=len(frames["vector_fits"]),
        fg_joint_observations=len(joint),
    )
    (report / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    (report / "README.md").write_text("\n\n".join(headline) + "\n")
    return report
