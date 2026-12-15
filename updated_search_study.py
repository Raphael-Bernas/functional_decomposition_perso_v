"""Replay the two updated lattice searches on the completed three-model deletion panels."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import fcntl
import json
import os
import socket
from pathlib import Path
import time

import numpy as np

from deletion_study import WORK, remember
from frontier_store import identity, save


RUN = 'deletion-updated-search-v1'
MODELS = ('qwen2b', 'llama', 'gemma-base')
SEEDS = (0, 1)
NEW_METHODS = ('parent_centered', 'parent_original', 'vin_centered', 'vin_original')
BASE_COLUMNS = ('method', 'budget', 'budget_fraction', 'queries', 'nonzero', 'order', 'audit_r2',
                'local_tv', 'uniform_r2', 'audit_r2_p65', 'audit_r2_p90')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    from hashlib import file_digest
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_grid(folder, case):
    from deletion_core.lattice import PhysicalDeletionGame
    from deletion_extended_fit import _read_cube

    source = folder/'deletion'
    d, cid = case['d'], case['id']
    intervention = read(source/'intervention.json')
    condition = read(source/'condition.json')
    coords = read(folder/'output_coordinates.json')
    if ((condition['case'], condition['d'], condition['task']) != (cid, d, case['task'])
            or len(coords['top_ids']) != 128 or len(set(coords['top_ids'])) != 128
            or coords['choice_ids'] != condition['native']['choice_ids']):
        raise ValueError(f'{cid}: reference prompt or output coordinates disagree')
    positions = intervention['positions']
    intact = np.asarray(intervention['anchors'][0], dtype='<i4')
    baseline = np.asarray(intervention['baseline'], dtype='<i4')
    if (len(positions) != d or sorted(set(positions)) != positions
            or positions[0] < 0 or positions[-1] >= len(intact)
            or len(intact) != condition['L'] or (intact < 0).any()):
        raise ValueError(f'{cid}: invalid editable positions or intact prompt')
    expected = intact.copy()
    expected[positions] = -1
    if not np.array_equal(expected, baseline):
        raise ValueError(f'{cid}: baseline differs from deleting exactly the editable positions')
    y, validation, keys = _read_cube(source, d)
    game = PhysicalDeletionGame(y, intact, positions, baseline)
    geometry = case['model_geometry']
    if (geometry['positions'] != positions or geometry['L'] != len(intact)
            or geometry['choice_ids'] != coords['choice_ids'] or condition['passage_id'] != case['passage_id']
            or condition['gold'] != case['gold'] or geometry['physical_partition_sha256'] != identity(game.ids)):
        raise ValueError(f'{cid}: grid disagrees with the frozen model-specific passage geometry')
    if not np.array_equal(keys, game.ids) or condition['unique_inputs'] != len(game.lookup):
        raise ValueError(f'{cid}: stored physical IDs disagree with actual shortened token sequences')
    hashes = {name: digest(path) for name, path in (
        ('truth_sha256', source/'truth.npz'), ('original_intervention_sha256', source/'intervention.json'),
        ('condition_sha256', source/'condition.json'), ('coordinates_sha256', folder/'output_coordinates.json'))}
    return intervention, y, validation, keys, hashes


def check_design(case, seed, original, saved_validation, grid_hashes, reference, design, historical):
    from deletion_core.fit import fit_seed as old_fit_seed
    from deletion_extended_fit import _randomize, budgets_for
    from deletion_extended_report import check_seed
    from matched_deletion import audit_draws

    cid, d = case['id'], case['d']
    job = dict(case=cid, d=d, replicate=seed, include_proxy=True, budgets=list(budgets_for(d)),
               fit_seed=old_fit_seed(cid, seed), truth_sha256=grid_hashes['truth_sha256'],
               original_intervention_sha256=grid_hashes['original_intervention_sha256'])
    if any(record.get(k) != v for record in (design, historical) for k,v in job.items()):
        raise ValueError(f'{cid}/{seed}: saved design or old fit differs from reference data or protocol')
    check_seed(historical, cid, d, seed)
    if historical['status'] != 'ok':
        raise ValueError(f'{cid}/{seed}: expected a previously scored reference fit')
    expected, expected_validation = _randomize(cid, d, original, saved_validation, seed)
    if (design['positions'] != original['positions'] or not np.array_equal(design['anchors'], expected['anchors'])
            or not np.array_equal(design['validation'], expected_validation)):
        raise ValueError(f'{cid}/{seed}: actual saved selector draws differ from frozen design')
    audit_draws(reference, design)
    bank = np.asarray(design['anchors'])
    intact = np.asarray(original['anchors'][0])
    positions = design['positions']
    fixed = np.ones(len(intact), dtype=bool)
    fixed[positions] = False
    if (bank.shape != (8, len(intact)) or not np.array_equal(bank[0], intact)
            or not np.all(bank[:,fixed] == intact[fixed])
            or not np.all((bank[:,positions] == -1) | (bank[:,positions] == intact[positions]))):
        raise ValueError(f'{cid}/{seed}: anchor contains a different fixed or edited token')
    masks = (bank[:,positions] != -1) @ (1 << np.arange(d))
    val = np.asarray(design['validation'])
    if (masks[0] != (1 << d)-1 or masks[1] != 0 or val.shape != (128,)
            or not np.issubdtype(val.dtype, np.integer) or np.any((val < 0) | (val >= 1 << d))):
        raise ValueError(f'{cid}/{seed}: invalid anchor endpoints or validation selectors')
    return masks, val


def historical_stops(folder):
    """Read the three original, contemporaneous stops from the search trace."""
    with np.load(folder/'lattice_trace.npz', allow_pickle=False) as trace:
        stops = json.loads(trace['threshold_stops'].item())
        coefs = {m:trace[m] for m in ('centered','original')}
    with (folder/'lattice_checkpoints.csv').open(newline='') as stream:
        blocks = [r for r in csv.DictReader(stream) if r['block_kind'] == 'paid-block']
    rows = []
    for method, coef in coefs.items():
        checkpoints = {int(r['terms']):r for r in blocks if r['method'] == method}
        for epsilon in (.1,.05,.01):
            stop = stops.get(str(epsilon))
            n = max(checkpoints) if stop is None else stop['paid_count']-1
            r = checkpoints[n]
            norms = np.linalg.norm(coef[:n+1], axis=1)
            rows.append(dict(method=method, epsilon=epsilon, reached=stop is not None, n_terms=n,
                    fit_queries=int(r['fit_queries']) if stop is None else stop['cost']['queries'],
                    computed=None if stop is None else stop['computed_nodes']-1, reached_order=int(r['order']),
                    anchor_r2=1-float(r['anchor_mse'])/float(r['anchor_variance']) if float(r['anchor_variance']) else None,
                    audit_r2=float(r['audit_r2']),
                    local_tv=float(r['local_tv']), uniform_r2=float(r['uniform_r2']),
                    nonzero=int((norms[1:] > 1e-12*max(1.,norms.max())).sum())))
    return rows


def replay_case(task):
    """Commit the two seeds independently. Reuse completed seeds after checking their inputs."""
    from updated_search_fit import fit_seed

    cohort, model, case, model_root, qwen_root, root, protocol_sha, panel_sha = task
    cid = case['id']
    folder = model_root/'cases'/cid
    original, y, saved_validation, keys, grid_hashes = load_grid(folder, case)
    reused = 0
    for seed in SEEDS:
        source = folder/f'seed-{seed}'
        dest = root/cohort/model/'cases'/cid/source.name/'result.json'
        reference_path = qwen_root/'cases'/cid/source.name/'design.json'
        hashes = grid_hashes | {name:digest(path) for name,path in (
            ('design_sha256',source/'design.json'), ('baseline_result_sha256',source/'result.json'),
            ('qwen_design_sha256',reference_path), ('old_trace_sha256',source/'lattice_trace.npz'),
            ('old_checkpoint_sha256',source/'lattice_checkpoints.csv'))}
        metadata = dict(cohort=cohort, model=model, case=cid, d=case['d'], task=case['task'],
                        span_kind=case['span_kind'], replicate=seed, protocol_sha256=protocol_sha,
                        panel_sha256=panel_sha, source_hashes=hashes)
        if dest.exists():
            shard = read(dest)
            signature = shard.pop('result_sha256', None)
            if signature != identity(shard) or any(shard.get(k) != v for k,v in metadata.items()):
                raise ValueError(f'{dest}: checkpoint or source changed; cannot resume this protocol')
            reused += 1
            continue
        historical = read(source/'result.json')
        design = read(source/'design.json')
        anchors, val = check_design(case, seed, original, saved_validation, grid_hashes,
                                    read(reference_path), design, historical)
        new, native, traces = fit_seed(y, keys, anchors, val, cid, seed)
        expected = {(m,b) for m in NEW_METHODS for b in design['budgets']}
        if (len(new) != len(expected) or {(r['method'],r['budget']) for r in new} != expected
                or any(not np.isfinite(r['audit_r2']) or not 1 <= r['queries'] <= r['budget']
                       or not 0 <= r['nonzero'] < len(y) for r in new)):
            raise ValueError(f'{cid}/{seed}: invalid updated-search fit set')
        expected_stops = {(m,e) for m in NEW_METHODS for e in (.1,.05,.01)}
        if len(native) != len(expected_stops) or {(r['method'],r['epsilon']) for r in native} != expected_stops:
            raise ValueError(f'{cid}/{seed}: missing or duplicate native stops')
        fits = []
        for r in historical['fits']:
            fits.append({k:r[k] for k in BASE_COLUMNS} | dict(validation_r2=r.get('validation_r2'),
                        terms_per_evaluation=r['nonzero']/r['queries']))
        shard = metadata | dict(fits=fits+new, native=historical_stops(source)+native, traces=traces)
        save(dest, shard | dict(result_sha256=identity(shard)))
    return reused


def jobs(cohorts, root, protocol_sha):
    for name, panel in cohorts.items():
        availability = {r['case']:r for r in panel.coverage}
        for case in panel.frozen_cases or panel.cases:
            row = availability[case['id']]
            for model in MODELS:
                if row[model] != 'scored' or row['qwen2b'] not in ('scored', 'undefined', 'excluded'):
                    continue
                brief = {key:case[key] for key in ('id','d','task','span_kind','passage_id','gold')}
                brief['model_geometry'] = case['geometry'][model]
                yield (name,model,brief,panel.model_roots[model],panel.model_roots['qwen2b'],root,
                       protocol_sha,panel.panel_sha256)


def study_plan(root):
    """The scientific fit is independent of which sealed passages currently exist."""
    files = ('updated_search_fit.py', 'updated_search_engine.py')
    hashes = {name:digest(Path(__file__).with_name(name)) for name in files}
    settings = dict(methods=list(NEW_METHODS), models=list(MODELS), seeds=list(SEEDS))
    path = root/'plan.json'
    if path.exists():
        old = read(path)
        if old.get('schema') == 1:
            # ef1b308 hashed the scheduler too. Its fit, pricing and shard format are unchanged.
            if (any(old.get(k) != v for k,v in settings.items()) or
                old['code_sha256'] != hashes | {'updated_search_study.py':
                    'bffca6d58b6ea34a84b45a616d8c94baeb73c8a5907b3932f5503e536005bf9d'}):
                raise ValueError(f'{path}: cannot reuse this legacy scientific protocol')
            return old
    plan = dict(schema=2, **settings, code_sha256=hashes)
    remember(path, plan)
    return plan


def check_sources(root, plan, cohorts):
    path = root/'source_panels.json'
    before = read(path) if path.is_file() else {}
    saved = dict(before)
    for name,panel in cohorts.items():
        fixed = panel.source_identity
        if plan['schema'] == 1:
            old = plan['cohorts'][name]
            if (old['panel_sha256'] != panel.panel_sha256 or
                    any(old['provenance'].get(k) != v for k,v in fixed.items()) or
                    list(old['scored_cases']) != [c['id'] for c in panel.cases]):
                raise ValueError(f'{name}: source disagrees with the frozen legacy replay')
        if saved.setdefault(name, fixed) != fixed:
            raise ValueError(f'{name}: frozen source identity changed during replay')
    if saved != before:
        save(path, saved)


def fit_available(schedule, workers, on_done):
    from threadpoolctl import threadpool_limits

    schedule = iter(schedule)
    with ProcessPoolExecutor(max_workers=workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        pending = {}
        def submit():
            task = next(schedule, None)
            if task:
                pending[pool.submit(replay_case,task)] = (task[0],task[1],task[2]['id'])
        for _ in range(workers):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                key = pending.pop(future)
                try:
                    reused = future.result()
                except Exception as exc:
                    raise RuntimeError(f'{key}: {exc}') from exc
                on_done(key,reused)
                submit()


def producer_clock(work):
    folder = work/'runs/deletion-replication-v1'
    clock_file = folder/'clock.json'
    clock = read(clock_file) if clock_file.is_file() else {}
    state_file = folder/'progress.json'
    state = read(state_file) if state_file.is_file() else {}
    return dict(status=clock.get('status','absent'), active=clock.get('active',False),
                heartbeat=clock.get('updated'), stage=state.get('stage'), updated=state.get('updated'),
                host=state.get('host'), pid=clock.get('pid'))


def snapshot(work, scope, clock):
    from updated_search_cohorts import discover

    names = ('original','replication') if scope == 'both' else (scope,)
    folder = work/'runs/deletion-replication-v1'
    # The first snapshot can precede the creation of the producer's frozen panel
    # and model queues. The original source is already usable independently.
    if 'replication' in names and (clock['active'] or clock['status'] == 'absent'):
        required = ['progress.json', 'workload.json', 'design/panel.json',
                    *(f'{m}/{p}.json' for m in MODELS for p in ('queue','protocol'))]
        if not all((folder/p).is_file() for p in required):
            names = tuple(n for n in names if n != 'replication')
    return discover(work,names,live=True) if names else {}


def progress_path(root, scope='both'):
    return root/('progress.json' if scope == 'both' else f'progress-{scope}.json')


def follow(root, work, args):
    started = time.monotonic()
    verified = set()
    reused = 0
    scope = args.cohort
    progress = dict(scope=scope, pid=os.getpid(), host=socket.gethostname())
    output = root/('report' if scope == 'both' else f'report-{scope}')
    def update(status, *, announce=True, **extra):
        state = dict(progress, status=status, updated=time.time(),
                     this_invocation_seconds=time.monotonic()-started,
                     verified_seeds=2*len(verified), reused_seeds=reused)
        state.update(extra)
        save(progress_path(root,scope),state)
        if announce and 'last_completed' not in extra:
            print(f"{status}: {state.get('verified_seeds')}/{state.get('planned_seeds','?')} "
                  f"available seeds; source {state.get('producer',{}).get('status','unknown')}", flush=True)

    def done(key, reused_seeds):
        nonlocal reused
        verified.add(key)
        reused += reused_seeds
        update('running',last_completed=list(key))

    reported = None
    last_reported = 0.
    def clock_now():
        if scope == 'original':
            return dict(status='outside_scope', active=False, heartbeat=None, updated=None)
        return producer_clock(work)

    try:
        update('checking_sources')
        from updated_search_report import build_report

        plan = study_plan(root)
        protocol = identity(plan)
        while True:
            clock = clock_now()
            cohorts = snapshot(work,scope,clock)
            check_sources(root,plan,cohorts)
            tasks = list(jobs(cohorts,root,protocol))
            by_key = {(t[0],t[1],t[2]['id']):t for t in tasks}
            if len(by_key) != len(tasks) or not verified <= by_key.keys():
                raise ValueError('A previously sealed source disappeared, or the source contains duplicate jobs.')
            progress.update(planned_seeds=len(tasks)*2, producer=clock,
                            source_joint_passages={k:len(v.cases) for k,v in cohorts.items()})
            pending = [task for key,task in by_key.items() if key not in verified]
            if pending and not args.report:
                update('running')
                fit_available(pending,args.workers,done)
            fresh = cohorts.get('replication')
            terminal = bool(fresh and fresh.provenance['source_terminal'])
            # Read the heartbeat again: a large fit wave can take much longer than a watchdog tick.
            latest = clock_now()
            marker = (clock['status'], clock['updated'])
            changed = (latest['status'], latest['updated']) != marker
            progress['producer'] = latest
            stale = (latest['active'] and latest['heartbeat'] is not None
                     and time.time()-latest['heartbeat'] > 600)
            if scope == 'original' or terminal or args.snapshot or args.report:
                result = 'complete' if scope == 'both' and terminal else 'caught_up'
            elif changed:
                result = None  # consume receipts committed during this wave before deciding to exit
            elif not latest['active'] or stale:
                result = 'source_stalled' if stale else 'source_unavailable'
            else:
                result = None
            coverage = {label:identity(panel.coverage) for label,panel in cohorts.items()}
            due = (reported is None or coverage != reported and
                   (result is not None or time.monotonic()-last_reported >= 600))
            if cohorts and (due or terminal):
                update('reporting')
                build_report(root, cohorts, output=output)
                last_reported, reported = time.monotonic(), coverage
            if result:
                extra = {}
                if args.report and cohorts:
                    counts = read(output/'counts.json')
                    sealed = sum(sum(c['completed_seeds_by_model'].values()) for c in counts.values())
                    extra.update(verified_seeds=sealed)
                    if result == 'complete' and (sealed != len(tasks)*2 or
                            any(counts[k]['updated_all_three'] != len(c.cases) for k,c in cohorts.items())):
                        result = 'partial_report'
                update(result, **extra)
                return
            # A change in stage or receipt-producing work since the snapshot can be
            # consumed immediately. Between updates the coordinator sleeps without fit workers.
            update('waiting_for_replication')
            while (latest['status'],latest['updated']) == marker:
                time.sleep(args.poll_seconds)
                latest = clock_now()
                if latest['active'] and latest['heartbeat'] and time.time()-latest['heartbeat'] > 600:
                    break
                progress['producer'] = latest
                update('waiting_for_replication', announce=False)
    except BaseException as exc:
        update('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK, help='Root of the historical results store')
    parser.add_argument('--workers', type=int, default=2, help='Parallel passage/model CPU workers')
    parser.add_argument('--cohort', choices=('both','original','replication'), default='both')
    parser.add_argument('--snapshot', action='store_true', help='Fit the source receipts available now, then exit')
    parser.add_argument('--poll-seconds', type=int, default=120, help='Idle interval while following the producer')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--status', action='store_true')
    actions.add_argument('--report', action='store_true', help='Regenerate tables from sealed seeds')
    args = parser.parse_args(argv)
    if args.workers < 1 or args.poll_seconds < 1:
        parser.error('Use at least one worker and a positive polling interval')
    work = args.work_dir.expanduser().resolve()
    root = work/'runs'/RUN
    if args.status:
        print(root)
        state = progress_path(root,args.cohort)
        print(json.dumps(read(state), indent=2) if state.exists() else 'No progress recorded.')
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another updated-search process is active. Use --status.')
        follow(root,work,args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
