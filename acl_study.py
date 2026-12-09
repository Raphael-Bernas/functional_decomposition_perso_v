"""Resumable Qwen token audit. Run from a terminal or use --status / --report."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import contextlib
import fcntl
import gzip
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import platform
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STUDY = "acl-token-usecase-v1"
SEEDS = (314159, 314160, 314161)
LIVE_SEEDS = (*SEEDS, 314162, 314163)


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if hasattr(value, "tolist"):
        return clean_json(value.tolist())
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def encode(value):
    return json.dumps(
        clean_json(value), separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save(path, value):
    data = encode(value)
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=2, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def fixed(path, record):
    if path.exists():
        if load(path) != clean_json(record):
            raise ValueError(f"Run configuration changed: {path}. Use a separate --run-dir.")
    else:
        save(path, record)


def rotate_cases(cases):
    buckets = defaultdict(deque)
    for c in sorted(cases, key=lambda c: (c["block"], c["case_id"])):
        buckets[c["family"]].append(c)
    order = []
    while any(buckets.values()):
        for f in sorted(buckets):
            if buckets[f]:
                order.append(buckets[f].popleft())
    return order


def figure_plan(args, work):
    from acl_study_data import build_manifest
    from acl_study_qa import qa_cases

    data = build_manifest() + qa_cases(work / "data", count=2 if args.profile == "smoke" else 96)
    if args.profile == "smoke":
        # Includes source discovery, unseen published conditions, ballot and both QA swaps.
        take = {
            "grammar": [c for c in data if c["family"] == "nested" and c["block"] in (0, 1, 4)],
            "other": [
                next(c for c in data if c["family"] == f and c["split"] != "calibration")
                for f in ("parity3", "fgd_gap", "fgd_filled")
            ],
            "qa": [
                c
                for c in data
                if c["panel"] == "qa" and c["block"] == 0 and "arc_easy" in c["family"]
            ],
        }
        data = sum(take.values(), [])
    cases = rotate_cases([c for c in data if c["split"] == "calibration"]) + rotate_cases(
        [c for c in data if c["split"] != "calibration"]
    )
    assert len({c["case_id"] for c in cases}) == len(cases)
    return cases


def small(row):
    out = {k: v for k, v in row.items() if isinstance(v, (str, int, bool, float)) or v is None}
    for degree, values in (row.get("rank_by_order") or row.get("raw_rank_by_order") or {}).items():
        for key in ("model_top_hit", "model_top_utility", "annotated_top_hit"):
            if key in values:
                out[f"{key}_order{degree}"] = values[key]
    for degree, value in enumerate(row.get("projected_fresh_r2_by_order", []), 1):
        out[f"projected_fresh_r2_order{degree}"] = value
    return out


def score_quality(case, arrays):
    import numpy as np

    q = {}
    panel = case["panel"]
    v = arrays["values"]
    if "answer_ids" in arrays:
        q.update(
            mean_answer_mass=float(arrays["answer_mass"].mean()),
            mean_native_in_answers=float(np.isin(arrays["top1_id"], arrays["answer_ids"]).mean()),
        )
    if "gold" in arrays:
        gold = arrays["gold"]
        pred = arrays["choice_winner"]
        correct = gold == pred
        q.update(
            accuracy=float(correct.mean()),
            balanced_accuracy=float(np.mean([correct[gold == g].mean() for g in np.unique(gold)])),
            unrestricted_accuracy=float((arrays["top1_id"] == arrays["answer_ids"][gold]).mean()),
        )
    if panel == "qa":
        i = case["intact_index"]
        g = case["gold_index"]
        q.update(
            intact_correct=bool(arrays["choice_winner"][i] == g),
            intact_probability=float(v[i]),
            intact_unrestricted_correct=bool(arrays["top1_id"][i] == arrays["answer_ids"][g]),
            fraction_edits_retaining_original_answer=float((arrays["choice_winner"] == g).mean()),
        )
    return q


def load_arrays(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def save_arrays(path, arrays):
    import numpy as np

    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def get_oracle(model, case, batch):
    from acl_study_oracle import CaseOracle
    from acl_study_data import materialize
    from acl_study_qa import materialize_qa

    return CaseOracle(
        model, case, (materialize_qa if case["panel"] == "qa" else materialize)(case), batch
    )


def effects(case, result, raw):
    from acl_study_data import published_effects

    answer = []
    if case["panel"] != "published":
        return answer
    truth = published_effects(case, raw)
    for row in result["published_rows"]:
        for readout, key in [("canonical", "raw_prediction"), ("cached", "raw_prediction_cached")]:
            if key not in row:
                continue
            for name, val in published_effects(case, row[key]).items():
                answer.append(
                    dict(
                        context=name,
                        method=row["method"],
                        readout=readout,
                        true_margin=truth[name]["margin"],
                        true_pass=truth[name]["pass"],
                        **val,
                    )
                )
    return answer


def case_study(out, case, model, batch, seeds, calibrations, progress):
    from acl_study_methods import analyze_case
    from acl_study_reuse import discover_policies, evaluate_reuse

    target = out / "cases" / case["case_id"]
    target.mkdir(parents=True, exist_ok=True)
    if (target / "summary.json").is_file():
        return
    progress("model truth")
    table = target / "truth.npz"
    if not table.exists():
        oracle = get_oracle(model, case, batch)
        save_arrays(table, oracle.score(range(len(oracle.prompts)), details=True))
    arr = load_arrays(table)
    raw = arr["values"]
    res = dict(
        case_id=case["case_id"], quality=score_quality(case, arr), seeds=[], reuse=[], vector=[]
    )
    for i, seed in enumerate(seeds):
        progress(f"scalar seed {seed}")
        path = target / f"seed-{seed}.json.gz"
        if path.exists():
            r = load(path)
        else:
            r = analyze_case(case, raw, seed)
            save(path, r)
        if i == 0:
            res["truth"] = {k: v for k, v in r["truth"].items() if k.startswith("raw_")}
        comp = r.get("published_rows") or r.get("complementary_rows", [])
        res["seeds"].append(
            dict(
                seed=seed,
                truth=r["truth"],
                rows=[small(v) for v in r["rows"]],
                complementary_rows=[small(v) for v in comp],
                effects=effects(case, r, raw),
            )
        )
        if i == 0 and case["panel"] == "qa" and case["block"] < 16:
            from acl_study_vector import analyze_vector

            path = target / "top128.json.gz"
            if path.exists():
                v = load(path)
            else:
                progress("vector comparison")
                v = analyze_vector(arr["top128_other"], r["donor_ids"], r["recipient_ids"], seed)
                save(path, v)
            res["vector"] = [dict(small(x), seed=seed) for x in v["rows"]]
            res["vector_truth"] = v["truth"]
        if i == 0 and case["panel"] == "planted":
            path = target / "ideal-rule.json.gz"
            if path.exists():
                ideal = load(path)
            else:
                ideal = analyze_case(case, arr["gold"], seed)
                save(path, ideal)
            res["ideal"] = dict(
                seed=seed,
                truth=ideal["truth"],
                rows=[small(v) for v in ideal["rows"]],
                complementary_rows=[small(v) for v in ideal.get("complementary_rows", [])],
            )
    if case["panel"] == "grammar" and case["split"] == "test":
        progress("frozen-support transfer")
        fam = case["family"]
        path = out / "policies" / f"{fam}.json"
        if not path.exists():
            src = {
                cid: load_arrays(out / "cases" / cid / "truth.npz")["values"]
                for cid in calibrations[fam]
            }
            # gold_groups is accessed only for the explicitly labelled known-grammar arm.
            policy = discover_policies(src, prior_groups=case["gold_groups"], seed=1729)
            save(path, policy)
        reuse = evaluate_reuse(load(path), case["case_id"], raw, seeds=seeds)
        save(target / "reuse.json.gz", reuse)
        res["reuse"] = [small(r) for r in reuse]
    save(target / "summary.json", res)


def timed_case(out, case, model, batch, seed, mode, methods, progress):
    import numpy as np
    import torch
    from acl_study_methods import fit_method, _layout, _hybrids, _score, _split

    store = out / "live" / case["case_id"]
    prefix = f"{seed}-{mode}-"
    methods = [m for m in methods if not m.startswith("kernel") or int(m[6:]) <= len(case["shape"])]
    offset = (case["block"] + seed) % len(methods)
    methods = methods[offset:] + methods[:offset]
    if (
        "ridge_matched" in methods
        and "lattice" in methods
        and methods.index("lattice") > methods.index("ridge_matched")
    ):
        left = methods.index("ridge_matched")
        right = methods.index("lattice")
        methods[left], methods[right] = methods[right], methods[left]
    missing = [m for m in methods if not (store / (prefix + m + ".json")).exists()]
    if not missing:
        return
    target = out / "cases" / case["case_id"]
    raw = load_arrays(target / "truth.npz")["values"]
    oracle = get_oracle(model, case, batch)
    # Pay for model rows anew in fit_method. The separate table only audits numerical drift.
    ref = (
        load(target / f"seed-{seed}.json.gz")
        if (target / f"seed-{seed}.json.gz").exists()
        else None
    )
    refrows = (
        []
        if ref is None
        else ref["rows"]
        if mode == "multi"
        else ref.get("published_rows") or ref.get("complementary_rows", [])
    )
    byname = {r["method"]: r for r in refrows}
    budget = None
    fresh = None
    if mode == "multi":
        shape = tuple(case["shape"])
        _, recipients, held = _split(shape, seed)
        if len(held):
            fresh = raw[_hybrids(_layout(shape), held, recipients)].mean(axis=2)
    for m in missing:
        if m == "ridge_matched":
            cold = store / (prefix + "lattice.json")
            if not cold.is_file():
                raise RuntimeError("Matched timing requires the completed cold lattice fit")
            budget = load(cold)["unique_inputs"]
        progress(f"cold {mode} {m} bank {seed}")
        before = model.counters()
        responses = []
        cuda = getattr(model, "device", None) == "cuda"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        def pay(ids):
            y = oracle.score(ids)
            responses.append((ids, y))
            return y

        start = time.monotonic()
        pred, info = fit_method(
            m, case["shape"], pay, seed, budget=budget, complementary=mode == "complement"
        )
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        after = model.counters()
        meta = byname.get(m, {})
        ids_paid = [int(i) for ids, _ in responses for i in ids]
        error = max((float(np.max(np.abs(y - raw[ids]))) for ids, y in responses), default=0.0)
        recorded = dict(
            case_id=case["case_id"],
            mode=mode,
            seed=seed,
            method=m,
            seconds=elapsed,
            unique_inputs=info["unique_inputs"],
            status=info["status"],
            forwards=after["model_forwards"] - before["model_forwards"],
            physical_rows=after["model_rows"] - before["model_rows"],
            tokens=after["model_tokens"] - before["model_tokens"],
            max_abs_oracle_error=error,
            queries_equal_replay=(sorted(ids_paid) == sorted(meta["raw_ids"])) if meta else None,
            replay_status=meta.get("status"),
            fit_seconds=info["fit_seconds"],
            oracle_seconds=info["oracle_seconds"],
            max_order=info.get("max_order"),
        )
        if pred is not None and meta.get("predictions") is not None:
            recorded["max_prediction_difference"] = float(
                np.max(np.abs(pred - np.asarray(meta["predictions"])))
            )
        if pred is not None and fresh is not None:
            recorded.update({f"fresh_{k}": v for k, v in _score(pred, fresh).items()})
        if mode == "complement" and pred is not None:
            for name, key in [("raw", "raw_prediction"), ("cached_raw", "raw_prediction_cached")]:
                recorded.update(
                    {
                        f"{name}_{k}": v
                        for k, v in _score(np.asarray(info[key])[:, None], raw[:, None]).items()
                    }
                )
        if m == "ridge_matched":
            recorded["matched_to_cold_lattice_inputs"] = budget
        recorded["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
        save(store / (prefix + m + ".json"), recorded)


def time_transfer(out, case, by_id, model, batch, seed, progress):
    """Run each discovery policy cold once and use its actual support on unseen text."""
    import torch
    from acl_study_reuse import time_reuse_source, time_reuse_target

    family, cid = case["family"], case["case_id"]
    frozen = load(out / "policies" / f"{family}.json")
    methods = sorted(frozen["arms"])
    offset = (seed + case["block"]) % len(methods)
    methods = methods[offset:] + methods[:offset]
    source_dir = out / "live_reuse_source" / family
    target_dir = out / "live_reuse" / cid
    if all((target_dir / f"{seed}-{m}.json").exists() for m in methods):
        return
    synchronize = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(
        getattr(model, "device", None)
    )

    def counts(before):
        after = model.counters()
        return {
            key: after[raw] - before[raw]
            for key, raw in (
                ("physical_rows", "model_rows"),
                ("forwards", "model_forwards"),
                ("tokens", "model_tokens"),
            )
        }

    scorers = {}
    source_truth = {}
    arms = {}
    agrees = {}
    for m in methods:
        path = source_dir / f"{m}.json"
        if not path.exists():
            progress(f"cold transfer discovery {family} {m}")
            if not scorers:
                scorers = {
                    sid: get_oracle(model, by_id[sid], batch).score for sid in frozen["source_ids"]
                }
                source_truth = {
                    sid: load_arrays(out / "cases" / sid / "truth.npz")["values"] for sid in scorers
                }
            before = model.counters()
            receipt = time_reuse_source(
                m,
                scorers,
                seed=frozen["seed"],
                prior_groups=case["gold_groups"],
                synchronize=synchronize,
                audit_tables=source_truth,
            )
            receipt.update(
                counts(before),
                family=family,
                method=m,
                frozen_agreement=receipt["arm"]["support"] == frozen["arms"][m]["support"],
            )
            save(path, receipt)
        else:
            receipt = load(path)
        arms[m] = receipt["arm"]
        agrees[m] = receipt["frozen_agreement"]
    policies = {**frozen, "arms": arms}
    oracle = get_oracle(model, case, batch)
    truth = load_arrays(out / "cases" / cid / "truth.npz")["values"]
    for m in methods:
        path = target_dir / f"{seed}-{m}.json"
        if path.exists():
            continue
        progress(f"cold transfer target {m} bank {seed}")
        before = model.counters()
        result = time_reuse_target(
            policies, cid, truth, seed, m, oracle.score, synchronize=synchronize
        )
        result["unique_inputs"] = result["target_inputs"]
        result.update(counts(before), case_id=cid, method=m, seed=seed, frozen_agreement=agrees[m])
        save(path, result)


def forecast_timings(out, held, waves, methods, remaining):
    observed = defaultdict(list)
    by_id = {c["case_id"]: c for c in held}
    for path in (out / "live").glob("*/*.json"):
        cid = path.parent.name
        if cid not in by_id:
            continue
        row = load(path)
        for key in (by_id[cid]["family"], by_id[cid]["panel"], "*"):
            observed[key, row["mode"], row["method"]].append(row["seconds"])

    def estimate(case, mode, method):
        for name in (case["family"], case["panel"], "*"):
            for similar in (method, "kernel2", "lattice"):
                times = observed.get((name, mode, similar))
                if times:
                    return median(times)
        return 2.0

    costs = {}
    transfer_samples = defaultdict(list)
    for case_dir in (out / "live_reuse").glob("*"):
        if case_dir.name in by_id:
            seconds = sum(load(p)["seconds"] for p in case_dir.glob(f"{SEEDS[0]}-*.json"))
            if seconds:
                transfer_samples[by_id[case_dir.name]["family"]].append(seconds)
    for c in held:
        primary = "complement" if c["panel"] == "published" else "multi"
        modes = [primary, "complement"] if c["panel"] in ("planted", "qa") else [primary]
        # Include untimed setup / checks / IO and leave headroom for noisier CUDA jobs.
        eligible = [
            m for m in methods if not m.startswith("kernel") or int(m[6:]) <= len(c["shape"])
        ]
        costs[c["case_id"]] = 1.20 * (
            1
            + sum(0.15 + estimate(c, mode, m) for mode in modes for m in eligible)
            + (median(transfer_samples[c["family"]]) if transfer_samples[c["family"]] else 0)
        )
    count = 0
    elapsed = 0.0
    for _ in waves:
        for c in held:
            elapsed += costs[c["case_id"]]
            if elapsed <= remaining:
                count += 1
    return dict(
        seconds_available=remaining,
        predicted_case_banks_within_clock=count,
        candidate_case_banks=len(held) * len(waves),
        estimated_seconds_for_all=elapsed,
        estimated_seconds_per_case_bank=costs,
        basis="early same-device cold fits; conservative estimate, no use of fidelity",
    )


def worker(a, out, work):
    import numpy as np
    import torch
    from importlib.metadata import version
    from threadpoolctl import threadpool_limits
    from assets import prepare_model, checkpoint_info
    from model import NextTokenModel, get_device
    from models import get_model
    from acl_study_methods import METHODS, REPLAY_METHODS
    from acl_study_report import write_report

    deadline = float(os.environ["ACL_STUDY_CUTOFF"])
    parent = os.getppid()

    def guard():
        if time.monotonic() >= deadline or os.getppid() != parent:
            raise TimeoutError("Study clock reached the checkpoint boundary")

    def event(stage, **fields):
        guard()
        save(out / "progress.json", dict(stage=stage, updated=time.time(), **fields))

    event("preparing pinned inputs")
    device = get_device(a.device)
    model_dir = work / "models" / "qwen"
    legacy = work / "models" / "qwen3.5-0.8b"
    if not model_dir.exists() and legacy.is_dir():
        model_dir = legacy
    spec = get_model("qwen")
    prepare_model(model_dir, spec)
    _, weights = checkpoint_info(model_dir, "qwen", verify_weights=True)
    cases = figure_plan(a, work)
    seeds = SEEDS[:2] if a.profile == "smoke" else SEEDS
    deps = [
        "fair_lattice.py",
        "fair_oracle.py",
        "lattice.py",
        "scaling_eval.py",
        "scaling_methods.py",
        "compare_shap_sampled.py",
        "compare_shap.py",
        "compare_sobol.py",
        "compare_game.py",
        "metrics.py",
        "model.py",
        "models.py",
        "dataset.py",
        "assets.py",
        "requirements-acl.txt",
    ]
    files = [
        *ROOT.glob("acl_study*.py"),
        *(ROOT / p for p in deps),
        *sorted((ROOT / "assets" / "acl_study").glob("*.json")),
    ]
    plan = dict(
        study=STUDY,
        profile=a.profile,
        cases=cases,
        seeds=list(seeds),
        timing_seeds=list(seeds[:1] if a.profile == "smoke" else LIVE_SEEDS),
        methods=list(REPLAY_METHODS),
        live_methods=list(METHODS),
        weights=weights,
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else platform.machine(),
        device=device,
        batch_size=a.batch_size,
        dtype="float16" if device != "cpu" else "float32",
        packages={
            p: version(p)
            for p in ["torch", "transformers", "numpy", "shapiq", "scipy", "pandas", "pyarrow"]
        },
        code={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    plan["execution"] = dict(
        python=platform.python_version(),
        torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        matmul_precision=torch.get_float32_matmul_precision(),
    )
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        plan["execution"].update(
            compute_capability=list(torch.cuda.get_device_capability(0)),
            gpu_memory_bytes=props.total_memory,
        )
    fixed(out / "plan.json", plan)
    event("loading Qwen", total=len(cases))
    model = NextTokenModel(model_dir, device, "auto", spec)
    warm = model.tokenizer.encode("The answer is", add_special_tokens=False)
    model.logits([warm] * a.batch_size)
    # Warm the fixed shapiq estimator outside the paid CUDA timers even on resume.
    from acl_study_methods import fit_method

    fit_method("kernel2", (2,) * 6, lambda ids: np.sin(ids), seeds[0])
    cal = defaultdict(list)
    for c in cases:
        if c["panel"] == "grammar" and c["split"] == "calibration":
            cal[c["family"]].append(c["case_id"])
    held = [c for c in cases if c["split"] != "calibration"]
    by_id = {c["case_id"]: c for c in cases}
    family_seen = defaultdict(int)

    def update(c, phase, i, total, unit):
        return lambda label: event(
            phase, case=c["case_id"], work=label, index=i + 1, total=total, unit=unit
        )

    with threadpool_limits(1):
        for i, c in enumerate(cases):
            guard()
            case_study(
                out,
                c,
                model,
                a.batch_size,
                seeds,
                cal,
                update(c, "paired audit", i, len(cases), "cases"),
            )
            if c["split"] != "calibration":
                if c["panel"] == "grammar" and c["block"] % 4 == 0:
                    time_transfer(
                        out,
                        c,
                        by_id,
                        model,
                        a.batch_size,
                        seeds[0],
                        update(c, "transfer timing", i, len(cases), "cases"),
                    )
                family_seen[c["family"]] += 1
                if family_seen[c["family"]] <= 2:
                    complementary = c["panel"] == "published" or (
                        family_seen[c["family"]] == 2 and c["panel"] in ("planted", "qa")
                    )
                    mode = "complement" if complementary else "multi"
                    first_methods = (
                        ["lattice", "kernel2", "ridge_fixed"]
                        if a.profile == "smoke"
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
                    timed_case(
                        out,
                        c,
                        model,
                        a.batch_size,
                        seeds[0],
                        mode,
                        first_methods,
                        update(c, "first cold comparison", i, len(cases), "cases"),
                    )
        write_report(out)
        # Outcome-independent, balanced rounds. Unique raw model evaluations remain cold for every method.
        waves = seeds[:1] if a.profile == "smoke" else LIVE_SEEDS
        subset = (
            held
            if a.profile != "smoke"
            else [
                next(c for c in held if c["panel"] == "published"),
                next(c for c in held if c["panel"] == "qa"),
            ]
        )
        path = out / "timing_forecast.json"
        if not path.exists():
            save(
                path,
                forecast_timings(
                    out, subset, waves, METHODS, max(0.0, deadline - time.monotonic())
                ),
            )
        forecast = load(path)
        for w, seed in enumerate(waves):
            for i, c in enumerate(subset):
                guard()
                if c["panel"] == "grammar":
                    time_transfer(
                        out,
                        c,
                        by_id,
                        model,
                        a.batch_size,
                        seed,
                        update(c, "transfer timing", i, len(subset), "cases"),
                    )
                primary = "complement" if c["panel"] == "published" else "multi"
                modes = [primary]
                if c["panel"] in ("planted", "qa"):
                    modes.append("complement")
                for mode in modes:
                    pending = [
                        m
                        for m in METHODS
                        if (not m.startswith("kernel") or int(m[6:]) <= len(c["shape"]))
                        and not (out / "live" / c["case_id"] / f"{seed}-{mode}-{m}.json").exists()
                    ]
                    if pending and deadline - time.monotonic() < forecast[
                        "estimated_seconds_per_case_bank"
                    ][c["case_id"]] * len(pending) / (len(METHODS) * len(modes)):
                        event("budget reserved for report", case=c["case_id"], mode=mode, seed=seed)
                        return 75
                    timed_case(
                        out,
                        c,
                        model,
                        a.batch_size,
                        seed,
                        mode,
                        list(METHODS),
                        update(
                            c,
                            "cold timing",
                            w * len(subset) + i,
                            len(waves) * len(subset),
                            "case-banks",
                        ),
                    )
            write_report(out)
    event("all planned work finished")
    return 0


def paths(a):
    work = a.work_dir.expanduser().resolve()
    out = (
        a.run_dir.expanduser() if a.run_dir else work / "runs" / STUDY / "qwen" / a.profile
    ).resolve()
    if out == ROOT or ROOT in out.parents or work == ROOT or ROOT in work.parents:
        raise ValueError("Choose an external results directory")
    return work, out


def supervise(a, out):
    out.mkdir(parents=True, exist_ok=True)
    clock = out / "clock.json"
    limit = a.hours * 3600
    with (out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A worker already owns this results directory.")
        old = load(clock) if clock.exists() else {}
        previous = old.get("seconds", 0.0)
        if old.get("status") == "complete":
            print("Already complete:", out, flush=True)
            return 0
        if old.get("status") == "budget_reached" and limit <= old.get("limit_seconds", 0):
            print("Budget reached; the report is available at", out / "report")
            return 0
        previous += max(
            0.0, time.time() - float(os.environ.get("ACL_BOOTSTRAP_START", time.time()))
        )
        remaining = limit - previous
        if remaining <= 5:
            print("Active time limit reached:", out, flush=True)
            return 0
        started = time.monotonic()
        reserve = min(180, max(3, remaining * 0.10))
        soft = started + remaining - reserve
        env = os.environ.copy()
        env["ACL_STUDY_CUTOFF"] = str(soft)
        env["PYTHONUNBUFFERED"] = "1"
        interrupted = False

        def stop(*unused):
            nonlocal interrupted
            interrupted = True

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, stop)

        def write_clock(status):
            save(
                clock,
                dict(
                    status=status,
                    seconds=previous + time.monotonic() - started,
                    limit_seconds=limit,
                    updated=time.time(),
                    host=platform.node(),
                    pid=os.getpid(),
                ),
            )

        def terminate(p):
            if p.poll() is not None:
                return
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()

        base = [sys.executable, str(ROOT / "acl_study.py"), *sys.argv[1:]]
        status = "failed"
        code = 1
        with (out / "worker.log").open("a", buffering=1) as log:
            print("Starting Qwen study.", out, flush=True)
            print(f"\nLaunch {time.ctime()}", file=log)
            write_clock("running")
            p = subprocess.Popen(
                [*base, "--worker"],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
            try:
                while p.poll() is None and not interrupted and time.monotonic() < soft:
                    write_clock("running")
                    time.sleep(min(2, max(0.05, soft - time.monotonic())))
                terminate(p)
                if interrupted:
                    status = "interrupted"
                    code = 130
                elif time.monotonic() >= soft or p.returncode == 75:
                    status = "budget_reached"
                    code = 0
                elif p.returncode == 0:
                    status = "complete"
                    code = 0
                else:
                    code = p.returncode or 1
                if status in ("complete", "budget_reached"):
                    write_clock("reporting")
                    report = subprocess.Popen(
                        [*base, "--report"],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(lock.fileno(),),
                    )
                    try:
                        while (
                            report.poll() is None
                            and not interrupted
                            and time.monotonic() < started + remaining - 2
                        ):
                            time.sleep(0.25)
                        if report.poll() is None:
                            terminate(report)
                            status = "report_pending"
                            code = 2
                        elif report.returncode:
                            status = "report_failed"
                            code = report.returncode
                    finally:
                        terminate(report)
            finally:
                terminate(p)
                write_clock(status)
        print(
            f"{status} ({(previous + time.monotonic() - started) / 3600:.2f} active hours). {out}",
            flush=True,
        )
        if code:
            print("See", out / "worker.log", flush=True)
        return code


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("model", choices=["qwen"])
    pa.add_argument("--profile", choices=["study", "smoke"], default="study")
    pa.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    pa.add_argument("--hours", type=float, default=12)
    pa.add_argument("--batch-size", type=int, default=24)
    pa.add_argument(
        "--work-dir", type=Path, default=ROOT.parent / "token_decomposition_study_results"
    )
    pa.add_argument("--run-dir", type=Path)
    mode = pa.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = pa.parse_args()
    if not isfinite(a.hours) or a.hours <= 0 or a.hours > 12 or a.batch_size < 1:
        pa.error("Use 0 < hours <= 12 and a positive batch size")
    work, out = paths(a)
    if a.status:
        print(out)
        for f in ("clock.json", "progress.json", "report/counts.json"):
            if (out / f).exists():
                print(f, load(out / f))
        if (out / "timing_forecast.json").exists():
            fc = load(out / "timing_forecast.json")
            print(
                "After-core on-device forecast:",
                fc["predicted_case_banks_within_clock"],
                "of",
                fc["candidate_case_banks"],
                "optional case-banks",
            )
        if (out / "clock.json").exists():
            clock = load(out / "clock.json")
            print(
                "Remaining active-time allowance: %.2f h"
                % max(0, (clock["limit_seconds"] - clock["seconds"]) / 3600)
            )
            if clock["status"] in ("running", "reporting") and time.time() - clock["updated"] > 30:
                print(
                    "No recent supervisor heartbeat; check the host and tmux session before interpreting the last recorded state."
                )
        else:
            print("No clock for this run.")
        return 0
    if a.report:
        from acl_study_report import write_report

        write_report(out)
        return 0
    if a.worker:
        try:
            return worker(a, out, work)
        except TimeoutError:
            if time.monotonic() < float(os.environ["ACL_STUDY_CUTOFF"]):
                raise
            return 75
    return supervise(a, out)


if __name__ == "__main__":
    raise SystemExit(main())
