"""Replay the two updated lattice searches on the completed three-model deletion panels."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import fcntl
import json
import os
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
        for case in panel.cases:
            for model in MODELS:
                brief = {key:case[key] for key in ('id','d','task','span_kind','passage_id','gold')}
                brief['model_geometry'] = case['geometry'][model]
                yield (name,model,brief,panel.model_roots[model],panel.model_roots['qwen2b'],root,
                       protocol_sha,panel.panel_sha256)


def progress_path(root):
    return root/'progress.json'


def run(root, cohorts, protocol, workers):
    from threadpoolctl import threadpool_limits

    total = sum(len(c.cases) for c in cohorts.values())*len(MODELS)*len(SEEDS)
    started = time.monotonic()
    completed = reused = 0
    def update(status, **extra):
        save(progress_path(root), dict(status=status, planned_seeds=total, verified_seeds=completed,
             reused_seeds=reused, pid=os.getpid(), updated=time.time(),
             this_invocation_seconds=time.monotonic()-started, **extra))
    schedule = iter(jobs(cohorts, root, protocol))
    pending = {}
    update('running')
    try:
        # Seed files commit atomically. Keep at most one case per worker in flight on failure.
        with ProcessPoolExecutor(max_workers=workers, initializer=threadpool_limits, initargs=(1,)) as pool:
            def submit():
                task = next(schedule, None)
                if task:
                    pending[pool.submit(replay_case,task)] = (task[0],task[1],task[2]['id'])
            for _ in range(workers):
                submit()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    descriptor = pending.pop(future)
                    try:
                        reused += future.result()
                    except Exception as exc:
                        raise RuntimeError(f'{descriptor}: {exc}') from exc
                    completed += len(SEEDS)
                    update('running', last_completed=list(descriptor))
                    submit()
        update('reporting')
        from updated_search_report import build_report
        build_report(root, cohorts)
        update('complete')
    except BaseException as exc:
        update('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK, help='Root of the historical results store')
    parser.add_argument('--workers', type=int, default=2, help='Parallel passage/model CPU workers')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--status', action='store_true')
    actions.add_argument('--report', action='store_true', help='Regenerate tables from sealed seeds')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be at least one')
    work = args.work_dir.expanduser().resolve()
    root = work/'runs'/RUN
    if args.status:
        print(root)
        state = progress_path(root)
        print(json.dumps(read(state), indent=2) if state.exists() else 'No progress recorded.')
        return 0
    from updated_search_cohorts import discover

    root.mkdir(parents=True, exist_ok=True)
    with (root/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another updated-search process is active. Use --status.')
        cohorts = discover(work)
        module_root = Path(__file__).parent
        files = [p for p in module_root.glob('updated_search_*.py') if p.stem not in
                 ('updated_search_report','updated_search_cohorts')]
        plan = dict(schema=1, methods=list(NEW_METHODS), models=list(MODELS), seeds=list(SEEDS),
                    code_sha256={p.name:digest(p) for p in sorted(files)},
                    cohorts={k:dict(panel_sha256=c.panel_sha256, planned_count=c.planned_count,
                                    provenance=c.provenance, scored_cases=[r['id'] for r in c.cases]) for k,c in cohorts.items()})
        remember(root/'plan.json', plan)
        if args.report:
            from updated_search_report import build_report
            build_report(root, cohorts)
        else:
            run(root, cohorts, identity(plan), args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
