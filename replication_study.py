"""Fresh, paired three-model replication of the exact token-deletion experiment."""
import argparse
from collections import defaultdict
import csv
import fcntl
import gc
from hashlib import sha256
import math
from pathlib import Path
import statistics
import sys
import time

from deletion_study import ROOT, WORK, remember
from extended_deletion import SEEDS, progress, read, run_folder
from frontier_store import identity, save
from matched_deletion import audit_draws, matched_folder, reference_settings
from models import PAPER_MODELS, get_model
from paper_run import bounded, child_watchdog


HARD_SECONDS = 48 * 3600
FIXED_ALLOWANCE = 5 * 3600
SAFETY = 1.25
MAX_PASSAGES = 900
BLOCK = 30
REPORT_RESERVE = 30 * 60
REPORT_INTERVAL = 6 * 3600
DIMS = (8, 9, 10)


def study_root(work):
    return work / 'runs/deletion-replication-v1'


def freeze_workload(work, root):
    """Use prior complete two-seed passage timings only; never read earlier fidelity."""
    path = root / 'workload.json'
    if path.exists():
        observed = read(path)
        signature = observed.pop('sha256')
        if identity(observed) != signature or observed['hard_seconds'] != HARD_SECONDS:
            raise ValueError('Replication workload failed its integrity check.')
        return dict(observed, sha256=signature)
    by_model = {}
    counts = {}
    for key in PAPER_MODELS:
        previous = run_folder(work) if key == 'qwen2b' else matched_folder(work, key)
        if read(previous/'protocol.json')['model'] != get_model(key).manifest():
            raise ValueError(f'Wrong prior checkpoint for {key}.')
        timed = defaultdict(list)
        with (previous/'report/passages.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                if row['complete_job_timed'] != 'True':
                    continue
                elapsed = float(row['elapsed_seconds'])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f'Invalid historical passage time for {key}.')
                timed[int(row['d'])].append(elapsed)
        if any(not timed[d] for d in DIMS):
            raise ValueError(f'Missing measured {key} passage times by dimension.')
        by_model[key] = {str(d):statistics.mean(timed[d]) for d in DIMS}
        counts[key] = {str(d):len(timed[d]) for d in DIMS}
    per_passage = sum(statistics.mean(by_model[k].values()) for k in PAPER_MODELS)
    design_cycle = 15  # five tasks x three dimensions
    count = min(MAX_PASSAGES, int((HARD_SECONDS - FIXED_ALLOWANCE) / (SAFETY * per_passage)))
    count -= count % design_cycle
    if count < design_cycle:
        raise ValueError('One balanced design cycle exceeds the 48-hour allowance.')
    plan = dict(version=1, hard_seconds=HARD_SECONDS, setup_and_report_allowance_seconds=FIXED_ALLOWANCE,
                safety_factor=SAFETY, max_requested=MAX_PASSAGES, requested_count=count,
                historical_seconds_by_model_dimension=by_model, historical_timing_counts=counts,
                balanced_passage_seconds=per_passage, raw_forecast_seconds=count * per_passage,
                guarded_forecast_seconds=FIXED_ALLOWANCE + SAFETY * count * per_passage)
    plan['sha256'] = identity(plan)
    save(path, plan)
    return plan


def scientific_source_hash():
    modules = [*sorted((ROOT/'deletion_core').glob('*.py'))]
    for name in ('replication_panel', 'replication_study', 'deletion_panel', 'matched_deletion_panel',
                 'deletion_extended_fit', 'deletion_report', 'frontier_lattice', 'frontier_games',
                 'frontier_methods', 'frontier_analysis', 'frontier_proxy', 'frontier_protocol',
                 'compare_shap_sampled', 'fair_lattice', 'model', 'models'):
        modules.append(ROOT/f'{name}.py')
    return identity({str(path.relative_to(ROOT)):sha256(path.read_bytes()).hexdigest() for path in modules})


def completed_receipts(root, panel):
    complete = {model:{} for model in PAPER_MODELS}
    for model, records in complete.items():
        for case in panel['cases']:
            cid = case['id']
            parent = root/model/'cases'/cid
            done = parent/'done.json'
            if done.is_file():
                rec = read(done)
                if (rec['case'],rec['d'],rec['seeds'],rec['panel_sha256'],rec['model']) != (
                        cid,case['d'],list(SEEDS),panel['sha256'],model):
                    raise ValueError(f'Invalid completion receipt {done}')
                if not all((parent/f'seed-{s}'/'result.json').is_file() for s in SEEDS):
                    raise ValueError(f'Lost seed file for committed passage {done}')
                records[cid] = rec
    return complete


def affordable_block(cases, records, historical, load_times, seconds_left):
    """Choose the sequential prefix that can be completed for all three models."""
    observations = {k:defaultdict(list) for k in PAPER_MODELS}
    for k in PAPER_MODELS:
        for rec in records[k].values():
            if rec['full_timing']:
                observations[k][str(rec['d'])].append(rec['seconds'])
    need_load = set()
    estimate = 0.
    block = []
    for case in cases:
        cid, d = case['id'], str(case['d'])
        pending = [m for m in PAPER_MODELS if cid not in records[m]]
        if not pending:
            continue
        for key in pending:
            if key not in need_load:
                estimate += max(60., load_times.get(key, 0.))
                need_load.add(key)
            measured = observations[key][d]
            estimate += max(historical[key][d], statistics.mean(measured) if measured else 0.)
        if SAFETY * estimate + REPORT_RESERVE > seconds_left:
            break
        block.append(cid)
        if len(block) == BLOCK:
            break
    return block


def fit_passage(model, key, case, root, config, panel_sha):
    from deletion_core.games import collect
    from deletion_extended_fit import fit_extended_case
    from deletion_extended_report import check_seed

    start = time.monotonic()
    cid = case['id']
    folder = root/key/'cases'/cid
    source = folder/'deletion'
    cached = (source/'truth.npz').exists()
    collect(model, case, root/key, config['batch_request'])
    condition = read(source/'condition.json')
    if (condition['case'] != cid or condition['d'] != case['d'] or condition['L'] != case['L']
            or condition['native']['choice_ids'] != case['choice_ids']
            or read(source/'intervention.json')['positions'] != case['positions']):
        raise ValueError(f'Deletion game changed for {key}/{cid}.')
    statuses = []
    for seed in SEEDS:
        dest = folder/f'seed-{seed}'
        result = fit_extended_case(source, dest, replicate=seed, include_proxy=True)
        if not result['include_proxy']:
            raise ValueError(f'Incomplete estimator set on {cid}.')
        check_seed(result, cid, case['d'], seed)
        if key != 'qwen2b':
            qwen = root/'qwen2b'/'cases'/cid/dest.name/'design.json'
            audit_draws(read(qwen), read(dest/'design.json'))
        statuses.append(result['status'])
    receipt = dict(case=cid, d=case['d'], task=case['task'], span_kind=case['span_kind'], model=key,
                   seeds=SEEDS, seed_statuses=statuses, panel_sha256=panel_sha,
                   seconds=time.monotonic()-start, full_timing=not cached)
    save(folder/'done.json', receipt)
    return receipt


def run_model_block(key, ids, cases, root, config, panel_sha, source, records, end, load_times):
    import torch
    from model import NextTokenModel

    pending = [cid for cid in ids if cid not in records[key]]
    if not pending or time.monotonic() >= end - REPORT_RESERVE:
        return
    path, spec, revision = source
    progress(root, 'loading one model', model=key, block_passages=len(pending))
    start = time.monotonic()
    model = NextTokenModel(path, device='cuda', dtype=config['dtype'].removeprefix('torch.'), spec=spec)
    try:
        if model.device != 'cuda' or str(model.dtype) != config['dtype']:
            raise ValueError('Replicate device and precision must match the earlier Qwen run.')
        remember(root/key/'execution.json', dict(model=key, revision=revision, dtype=str(model.dtype),
                                                device=model.device))
        save(root/key/'hardware.json', dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))
        load_times[key] = time.monotonic() - start
        for cid in pending:
            if time.monotonic() >= end - REPORT_RESERVE:
                break
            progress(root, 'collecting and fitting two seeds', model=key, case=cid, d=cases[cid]['d'],
                     completed_by_model={m:len(r) for m,r in records.items()}, block_size=len(ids))
            records[key][cid] = fit_passage(model,key,cases[cid],root,config,panel_sha)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def worker(work, root, hard_end):
    from assets import checkpoint_path, checkpoint_info
    from frontier_proxy import warm_proxy
    from replication_panel import freeze_replication_panel, model_cases
    from replication_report import build_report
    from threadpoolctl import threadpool_limits

    config = reference_settings(run_folder(work))
    if warm_proxy() != '1.9.0':
        raise ValueError('Use the published ProxySHAP environment.')
    plan = freeze_workload(work, root)
    progress(root, 'screening fresh passages before model inference', requested=plan['requested_count'])
    panel = freeze_replication_panel(work, root/'design', plan['requested_count'])
    ordered = panel['cases']
    if not ordered or len(ordered) > plan['requested_count'] or len({c['id'] for c in ordered}) != len(ordered):
        raise ValueError('Empty, duplicated or oversized replication panel.')
    local = {}
    sources = {}
    base = {k:v for k,v in config.items() if k not in ('model','queue_sha256','hours')}
    source_hash = scientific_source_hash()
    for key in PAPER_MODELS:
        cases = model_cases(panel, key)
        if [c['id'] for c in cases] != [c['id'] for c in ordered]:
            raise ValueError('Case order differs across model projections.')
        queue_sha = identity(cases)
        remember(root/key/'queue.json', dict(cases=cases, sha256=queue_sha, panel_sha256=panel['sha256']))
        remember(root/key/'protocol.json', dict(base, model=get_model(key).manifest(), queue_sha256=queue_sha,
                 panel_sha256=panel['sha256'], source_settings_sha256=identity(config),
                 workload_sha256=plan['sha256'], scientific_source_sha256=source_hash, study='deletion-replication-v1'))
        local[key] = {c['id']:c for c in cases}
        progress(root, 'checking pinned checkpoint', model=key, planned_passages=len(ordered))
        path = checkpoint_path(work, key, download=True)
        spec, revision = checkpoint_info(path, key)
        sources[key] = (path, spec, revision)

    records = completed_receipts(root, panel)
    loads = {}
    last_report = time.monotonic()
    with threadpool_limits(limits=1):
        while ids := affordable_block(ordered, records, plan['historical_seconds_by_model_dimension'],
                                      loads, hard_end-time.monotonic()):
            for key in PAPER_MODELS:
                run_model_block(key, ids, local[key], root, config, panel['sha256'],
                                sources[key], records, hard_end, loads)
            if time.monotonic() >= hard_end - REPORT_RESERVE:
                break
            if (not (root/'report/counts.json').exists() or time.monotonic()-last_report >= REPORT_INTERVAL):
                progress(root, 'publishing completed three-model passages', completed_by_model={k:len(v) for k,v in records.items()})
                build_report(root,panel)
                last_report = time.monotonic()
    matched = len(set.intersection(*(set(v) for v in records.values())))
    reason = 'completed_frozen_panel' if matched == len(ordered) else 'insufficient_active_time_for_next_matched_passage'
    progress(root, 'writing final matched results', planned=len(ordered), matched=matched, reason=reason)
    report = build_report(root,panel)
    scored = read(report/'counts.json')['fully_scored_three_models']
    if not matched or not scored:
        raise RuntimeError(f'No three-model passage was jointly scored ({matched} completed). See {report}.')
    progress(root, 'complete', planned=len(ordered), matched=matched, jointly_scored=scored, reason=reason,
             completed_by_model={k:len(v) for k,v in records.items()}, panel_sha256=panel['sha256'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--status', action='store_true')
    actions.add_argument('--report', action='store_true')
    actions.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = parser.parse_args(argv)
    work = a.work_dir.expanduser().resolve()
    if work.is_relative_to(ROOT):
        parser.error('Choose an external results directory.')
    root = study_root(work)
    if a.status:
        print(root)
        for name in ('clock.json','progress.json','workload.json','report/counts.json'):
            if (root/name).is_file():
                print(name, read(root/name))
        if not (root/'clock.json').exists():
            print('No replication worker has started.')
        return 0
    if a.worker:
        end = child_watchdog()
        try:
            worker(work, root, end)
        except Exception as error:
            progress(root,'failed',error=f'{type(error).__name__}: {error}')
            raise
        return 0
    if a.report:
        from replication_report import build_report
        print(build_report(root,read(root/'design/panel.json')))
        return 0
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another three-model replication is active. Use --status.')
        if (root/'progress.json').is_file() and read(root/'progress.json')['stage'] == 'complete':
            print('This replication has finished.',root)
            return 0
        cmd = [sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--work-dir',str(work)]
        return bounded(cmd, root/'clock.json', HARD_SECONDS, lock)


if __name__ == '__main__':
    raise SystemExit(main())
