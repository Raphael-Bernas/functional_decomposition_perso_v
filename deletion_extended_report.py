"""Publish paired passage-level tables from completed two-seed Qwen extension cases."""
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from deletion_report import _paired_thresholds, paired_cost
from frontier_store import save


PRIMARY = {"original", "centered", "kernel", "faithful", "sobol", "svarm"}
FRACTIONS = (4, 6, 8, 10, 12, 14, 15, 16)
FIT_COLS = ("method", "budget", "budget_fraction", "audit_r2", "uniform_r2", "audit_r2_p65", "audit_r2_p90",
            "queries", "nonzero", "nonzero_at_1e_9", "order", "local_tv", "top3_order2", "top3_order3",
            "common_unseen_n", "common_unseen_mass", "common_unseen_r2")
TARGET = .90


def read(path):
    return json.loads(path.read_bytes())


def check_seed(result, cid, d, seed):
    if (result["case"], result["d"], result["replicate"]) != (cid, d, seed):
        raise ValueError(f"{cid}: a completed seed belongs to a different passage, dimension or replicate")
    if result["status"] == "excluded":
        if not result.get("reason") or result["fits"] or result["displays"] or result["targets"]:
            raise ValueError(f"{cid}: inconsistent exclusion")
        return
    methods = PRIMARY | ({"proxyshap"} if result["include_proxy"] else set())
    budgets = [n*(1 << d)//16 for n in FRACTIONS]
    if result["status"] != "ok" or result["budgets"] != budgets:
        raise ValueError(f"{cid}: unexpected seed status or budget design")
    expected = {(m,b) for m in methods for b in budgets}
    keys = [(r["method"], r["budget"]) for r in result["fits"]]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"{cid}: incomplete or duplicate fits in committed passage")
    for row in result["fits"]:
        if (row["case"] != cid or row["replicate"] != seed or row["d"] != d
                or not np.isfinite(row["audit_r2"]) or not 1 <= row["queries"] <= row["budget"]
                or not 0 <= row["nonzero"] < (1 << d) or row["budget_fraction"] != row["budget"] / (1<<d)):
            raise ValueError(f"{cid}: run identity, evaluation cost, or reconstruction differs from its protocol")


def compact_thresholds(result):
    fields = ("method", "budget", "budget_fraction", "basis", "first_passing_terms")
    rows = [dict((c, r[c]) for c in fields) for r in result["targets"] if r["target"] == TARGET]
    methods = {r["method"] for r in result["fits"]}
    d = result["d"]
    keys = [(r["method"], r["budget"], r["basis"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {
        (m,b,k) for m in methods for b in (1<<(d-1), 7*(1<<d)//8) for k in ("removed","product")
    }:
        raise ValueError(f"{result['case']}: missing or duplicate common-basis target diagnostics")
    return rows


def nested_cost(rows, value, keys):
    """Mean cost across seeds if both reach the target; keep the passage if either fails."""
    case_keys = ["case", "method", *keys]
    cases = rows.groupby(case_keys, sort=False, as_index=False).agg(
        mean_when_reached=(value, "mean"), seeds_reaching=(value, "count"))
    cases["cost"] = cases.mean_when_reached.where(cases.seeds_reaching.eq(2))
    cases["any_seed_reached"] = cases.seeds_reaching.gt(0)
    cases["both_seeds_reached"] = cases.seeds_reaching.eq(2)
    summary = cases.groupby(["method", *keys], as_index=False).agg(
        passages=("case","size"), passages_either_seed_reached=("any_seed_reached","sum"),
        passages_both_seeds_reached=("both_seeds_reached","sum"), median_cost_when_both_seeds_reached=("cost","median"))
    return cases.drop(columns=["mean_when_reached"]), summary, _paired_thresholds(cases, "cost", keys)


def tables(all_seeds, compact, displays):
    seed_fits = all_seeds.loc[all_seeds.in_joint_comparison].copy()
    if seed_fits.empty:
        return {"seed_fits":all_seeds}
    group = ["case", "task", "method", "budget", "budget_fraction"]
    metrics = [v for v in FIT_COLS if v not in group]
    for k in (2,3):
        value = seed_fits[f"top3_order{k}"]
        col = f"all_three_order{k}"
        seed_fits[col] = value.eq(1.).where(value.notna()).astype(float)
        metrics.append(col)
    grp = seed_fits.groupby(group, sort=False)
    passage = grp[metrics].mean().where(grp[metrics].count() == 2).reset_index()
    # Report variation between passages separately from seed sensitivity.
    passage["r2_seed_abs_difference"] = np.abs(grp.audit_r2.max() - grp.audit_r2.min()).to_numpy()
    by_budget = ["method","budget","budget_fraction"]
    summary = passage.groupby(by_budget, as_index=False).agg(
        passages=("case","size"), mean_r2=("audit_r2","mean"), sd_r2=("audit_r2","std"), median_r2=("audit_r2","median"),
        median_queries=("queries","median"), median_terms=("nonzero","median"), median_order=("order","median"),
        mean_half_l1=("local_tv","mean"), mean_uniform_r2=("uniform_r2","mean"),
        mean_r2_retention65=("audit_r2_p65","mean"), mean_r2_retention90=("audit_r2_p90","mean"),
        median_abs_seed_difference=("r2_seed_abs_difference","median"), mean_common_unseen_r2=("common_unseen_r2","mean"),
        common_unseen_defined=("common_unseen_r2","count"), median_common_unseen_mass=("common_unseen_mass","median"),
        mean_top3_pair_overlap=("top3_order2","mean"), pair_rank_defined=("top3_order2","count"),
        mean_top3_triple_overlap=("top3_order3","mean"), triple_rank_defined=("top3_order3","count"),
        mean_exact_top3_pairs=("all_three_order2","mean"), mean_exact_top3_triples=("all_three_order3","mean"))
    pairs, paired = paired_cost(passage)
    seed_min = seed_fits.assign(cost=seed_fits.queries.where(seed_fits.audit_r2 >= TARGET)).groupby(
        ["case","method","replicate"], as_index=False).cost.min()
    seed_min["target"] = TARGET
    costs, cost_summary, cost_paired = nested_cost(seed_min,"cost",["target"])
    compact["target"] = TARGET
    _, compact_summary, compact_paired = nested_cost(compact,"first_passing_terms",["budget","basis","target"])
    common = displays.groupby(["case","method","budget","basis","cap"],as_index=False)[["used","score"]].mean()
    display_summary = common.groupby(["method","budget","basis","cap"],as_index=False).agg(
        passages=("case","size"), mean_r2=("score","mean"), sd_r2=("score","std"),
        median_r2=("score","median"), median_display_terms=("used","median"))
    return {"seed_fits":all_seeds, "passage_fits":passage, "reconstruction_and_resources":summary,
            "paired_passages":pairs, "paired_resources":paired, "cost_to_90_by_passage":costs,
            "cost_to_90":cost_summary, "paired_cost_to_90":cost_paired, "common_basis_terms_to_90":compact_summary,
            "paired_common_basis_terms_to_90":compact_paired, "common_basis_display_curves":display_summary}


def write_frame(tmp, name, frame, d=None, kind=None):
    if frame.empty:
        return
    if d is not None:
        frame = frame.assign(d=d, span_kind=kind)
    path = tmp / f"{name}.csv"
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def report_extended(root):
    root = Path(root)
    out = root/"report"
    out.mkdir(parents=True, exist_ok=True)
    with (out/".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        panel = read(root/"queue.json")
        groups = defaultdict(list)
        for case in panel["cases"]:
            groups[case["d"],case["span_kind"]].append(case)
        coverage = []
        seed_status = []
        truth_order = []
        n_committed = n_scored = n_partial = n_excluded_seeds = 0
        with tempfile.TemporaryDirectory(dir=out) as directory:
            tmp = Path(directory)
            for (d, kind), cases in sorted(groups.items()):
                rows, compact_rows, display_rows = [], [], []
                for item in cases:
                    cid = item["id"]
                    folder = root/"cases"/cid
                    descriptor = dict(case=cid, task=item["task"], d=d, span_kind=kind)
                    if not (folder/"done.json").is_file():
                        partial = folder.is_dir()
                        n_partial += partial
                        coverage.append(dict(**descriptor, status="partial" if partial else "queued"))
                        continue
                    done = read(folder/"done.json")
                    n_committed += 1
                    results = [read(folder/f"seed-{seed}"/"result.json") for seed in range(2)]
                    if results[0]["truth_sha256"] != results[1]["truth_sha256"] or results[0]["include_proxy"] != results[1]["include_proxy"]:
                        raise ValueError(f"{cid}: seeds use different games or comparator sets")
                    for seed, result in enumerate(results):
                        check_seed(result,cid,d,seed)
                        seed_status.append(dict(**descriptor, replicate=seed, status=result["status"],
                                                reason=result.get("reason"), host_seconds=result.get("seconds")))
                    valid = [r for r in results if r["status"] == "ok"]
                    condition_file = folder/"deletion/condition.json"
                    condition = read(condition_file) if condition_file.is_file() else {}
                    native = condition.get("native", {})
                    coverage.append(dict(**descriptor, status="scored" if len(valid)==2 else "excluded",
                                         valid_seeds=len(valid), elapsed_seconds=done.get("seconds"),
                                         complete_job_timed=done.get("full_timing"), collection_seconds=condition.get("seconds"),
                                         unique_reference_inputs=condition.get("unique_inputs"), prompt_length=condition.get("L"),
                                         intact_choice_correct=native.get("constrained_correct"),
                                         intact_top1_correct=native.get("unrestricted_correct"),
                                         intact_gold_probability=native.get("gold_probability")))
                    n_excluded_seeds += 2-len(valid)
                    for order, share in results[0]["truth"]["variance_share_by_order"].items():
                        truth_order.append(dict(**descriptor, order=int(order), variance_share=share))
                    n_scored += int(len(valid) == 2)
                    for result in valid:
                        meta = dict(case=cid, task=item["task"], replicate=result["replicate"], in_joint_comparison=len(valid)==2)
                        rows.extend({k:r.get(k) for k in FIT_COLS} | meta for r in result["fits"])
                        if len(valid)==2:
                            compact_rows.extend(r | meta for r in compact_thresholds(result))
                            selected = [r for r in result["displays"] if r["cap"] in (8,16,32)]
                            keys = [(r["method"],r["budget"],r["basis"],r["cap"]) for r in selected]
                            expected = {(m,b,k,c) for m in {r["method"] for r in result["fits"]}
                                        for b in (1<<(d-1),7*(1<<d)//8) for k in ("removed","product") for c in (8,16,32)}
                            if len(keys) != len(expected) or set(keys) != expected:
                                raise ValueError(f"{cid}: incomplete common-basis display coverage")
                            display_rows.extend({k:r[k] for k in ("method","budget","basis","cap","used","score")} | meta
                                                for r in selected)
                if rows:
                    for name, frame in tables(pd.DataFrame(rows),pd.DataFrame(compact_rows),pd.DataFrame(display_rows)).items():
                        write_frame(tmp, name, frame, d, kind)
            write_frame(tmp,"passages",pd.DataFrame(coverage))
            write_frame(tmp,"seed_coverage",pd.DataFrame(seed_status))
            write_frame(tmp,"truth_variance_by_order",pd.DataFrame(truth_order))
            counts = dict(queue_sha256=panel["sha256"], queue_passages=len(panel["cases"]), committed_passages=n_committed,
                          jointly_scored_passages=n_scored, partial_passages=n_partial, excluded_seed_fits=n_excluded_seeds,
                          excluded_passages=n_committed-n_scored, remaining_unstarted=len(panel["cases"])-n_committed-n_partial,
                          statistics_unit="passage; average both valid seeds first, within dimension and span type",
                          cost_to_90="minimum observed charged inputs per seed; both seeds must reach .90",
                          progress_by_stratum=pd.DataFrame(coverage).groupby(["d","span_kind","status"]).size().rename("passages").reset_index().to_dict("records"),
                          updated=time.time())
            for path in sorted(tmp.iterdir()):
                path.replace(out/path.name)
            save(out/"counts.json", counts)
        return out
