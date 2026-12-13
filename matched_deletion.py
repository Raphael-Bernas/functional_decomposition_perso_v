"""Replay the Qwen extension on its common, completed passage panel without a duration limit."""
import argparse
import fcntl
import json
from importlib.metadata import version
from pathlib import Path
import time

from deletion_study import ROOT, WORK, remember
from extended_deletion import SEEDS, progress, read, run_folder
from frontier_store import identity, save
from models import get_model


MODELS = ('llama', 'gemma-base')


def matched_folder(work, model_key):
    return work / 'runs/deletion-matched-v1' / model_key


def wait_for_qwen(reference, root):
    """Wait before loading a model. Only the final committed Qwen cohort is eligible."""
    previous = None
    while True:
        clock_file = reference / 'clock.json'
        progress_file = reference / 'progress.json'
        clock = read(clock_file) if clock_file.exists() else {}
        status = clock.get('status', 'not started')
        stage = read(progress_file)['stage'] if progress_file.exists() else 'not started'
        if (status == 'complete' and stage == 'complete'
                or status == 'time_limit' and clock.get('active') is False):
            return
        if status in ('failed', 'time_limit') or stage in ('failed', 'interrupted') or status == 'complete':
            raise RuntimeError(f'Qwen reference requires attention: clock={status}, progress={stage}. '
                               'Resume/finalize Qwen and rerun this command.')
        # At completion the worker records its progress before the supervisor writes its clock.
        if (status, stage) != previous:
            progress(root, 'waiting for the finalized Qwen panel', reference_clock=status, reference_stage=stage)
            previous = (status, stage)
        time.sleep(60)


def reference_settings(reference):
    from deletion_extended_panel import DIMENSIONS
    config = read(reference / 'protocol.json')
    execution = read(reference / 'execution.json')
    expected = dict(model=get_model('qwen2b').manifest(), dimensions=list(DIMENSIONS),
                    seeds=list(SEEDS), retain_probability=.8, local_gold='all masks',
                    readout='intact top 128 + OTHER', code_version=1)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('The completed Qwen protocol differs from the extended deletion design.')
    spec = get_model('qwen2b').manifest()
    if any(execution['revision'].get(k) != v for k, v in spec.items()):
        raise ValueError('The Qwen execution used a different checkpoint.')
    if (execution['device'] != 'cuda' or execution['dtype'] != config['dtype']
            or config['dtype'] not in ('torch.float16', 'torch.float32', 'torch.bfloat16')
            or type(config['batch_request']) is not int or config['batch_request'] < 1):
        raise ValueError('Inconsistent Qwen inference settings.')
    expected_packages = {p: version(p) for p in ('torch', 'transformers', 'numpy', 'shapiq', 'scipy')}
    if config['package_versions'] != expected_packages or expected_packages['shapiq'] != '1.4.1':
        raise ValueError(f'Use the Qwen environment. Expected {config["package_versions"]}, found {expected_packages}.')
    return config


def audit_draws(reference_design, target_design):
    """Compare actual random choices by editable-position index across vocabularies."""
    import numpy as np
    keys = ('case', 'd', 'replicate', 'fit_seed', 'validation', 'budgets', 'include_proxy')
    if (any(reference_design[key] != target_design[key] for key in keys)
            or len(reference_design['validation']) != 128):
        raise ValueError('Seed, validation selectors, budgets or methods differ from Qwen.')
    def relative_anchors(design):
        return np.asarray(design['anchors'])[:, design['positions']] == -1
    if not np.array_equal(relative_anchors(reference_design), relative_anchors(target_design)):
        raise ValueError('Anchor deletion patterns differ from Qwen.')


def fit_panel(work, root, reference, model_key, config, manifest):
    import torch
    from assets import checkpoint_info, checkpoint_path
    from deletion_core.games import collect
    from deletion_extended_fit import fit_extended_case
    from deletion_extended_report import check_seed, report_extended
    from model import NextTokenModel
    from threadpoolctl import threadpool_limits

    progress(root, 'loading model on CUDA', model=get_model(model_key).hub_id)
    path = checkpoint_path(work, model_key, download=True)
    spec, revision = checkpoint_info(path, model_key)
    model = NextTokenModel(path, device='cuda', dtype=config['dtype'].removeprefix('torch.'), spec=spec)
    if str(model.dtype) != config['dtype'] or model.device != 'cuda':
        raise ValueError('Target model precision or device differs from Qwen.')
    remember(root / 'execution.json', dict(revision=revision, device=model.device, dtype=str(model.dtype)))
    save(root / 'hardware.json', dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))
    last_report = time.monotonic()
    cases = manifest['cases']
    with threadpool_limits(limits=1):
        for completed, case in enumerate(cases):
            cid, d = case['id'], case['d']
            parent = root / 'cases' / cid
            source = parent / 'deletion'
            done = parent / 'done.json'
            if done.exists():
                receipt = read(done)
                if (receipt['case'], receipt['d'], receipt['seeds'], receipt['panel_sha256']) != (
                        cid, d, list(SEEDS), manifest['panel_sha256']):
                    raise ValueError(f'Inconsistent completed passage receipt in {done}.')
                continue
            started = time.monotonic()
            cached = (source / 'truth.npz').exists()
            progress(root, 'collecting deletion grid', case=cid, d=d, completed=completed, total=len(cases))
            collect(model, case, root, config['batch_request'])
            descriptor = read(source / 'condition.json')
            if (read(source / 'intervention.json')['positions'] != case['positions']
                    or descriptor['d'] != d or descriptor['L'] != case['L']
                    or descriptor['native']['choice_ids'] != case['choice_ids']):
                raise ValueError(f'Token geometry or answer encoding changed for {cid}.')
            for seed in SEEDS:
                dest = parent / f'seed-{seed}'
                progress(root, 'fitting all methods', case=cid, d=d, seed=seed, completed=completed, total=len(cases))
                result = fit_extended_case(source, dest, replicate=seed, include_proxy=True)
                check_seed(result, cid, d, seed)
                audit_draws(read(reference / 'cases' / cid / dest.name / 'design.json'), read(dest / 'design.json'))
            save(done, dict(case=cid, d=d, span_kind=case['span_kind'], task=case['task'], seeds=SEEDS,
                            seconds=time.monotonic()-started, full_timing=not cached,
                            panel_sha256=manifest['panel_sha256']))
            if completed == 2 or time.monotonic()-last_report >= 1800:
                report_extended(root)
                last_report = time.monotonic()
    report_extended(root)
    counts = read(root / 'report/counts.json')
    if counts['committed_passages'] != len(cases) or counts['queue_sha256'] != manifest['sha256']:
        raise ValueError('Reported coverage differs from the frozen panel.')
    progress(root, 'complete', completed=len(cases), scored=counts['jointly_scored_passages'],
             panel_sha256=manifest['panel_sha256'])


def run(work, root, model_key):
    from frontier_proxy import warm_proxy
    from matched_deletion_panel import frozen_matched_queue

    reference = run_folder(work, 'qwen2b')
    wait_for_qwen(reference, root)
    config = reference_settings(reference)
    if warm_proxy() != '1.9.0':
        raise ValueError('The Qwen protocol requires the isolated shapiq 1.9.0 ProxySHAP environment.')
    progress(root, 'freezing common token geometry')
    manifest = frozen_matched_queue(work, root, model_key)
    if not manifest['cases']:
        raise ValueError('The common comparison panel is empty. See the saved eligibility audit.')
    remember(root / 'queue.json', manifest)
    protocol = {k:v for k,v in config.items() if k not in ('model', 'queue_sha256', 'hours')}
    remember(root / 'protocol.json', dict(protocol, model=get_model(model_key).manifest(),
             reference_protocol_sha256=identity(config), queue_sha256=manifest['sha256'],
             panel_sha256=manifest['panel_sha256'], wall_time_limit_seconds=None))
    counts_file = root / 'report/counts.json'
    if counts_file.is_file():
        counts = read(counts_file)
        if (counts['committed_passages'] == len(manifest['cases'])
                and counts['queue_sha256'] == manifest['sha256']
                and all((root / 'cases' / c['id'] / 'done.json').is_file() for c in manifest['cases'])):
            progress(root, 'complete', completed=len(manifest['cases']), scored=counts['jointly_scored_passages'],
                     panel_sha256=manifest['panel_sha256'])
            return
    fit_panel(work, root, reference, model_key, config, manifest)


def publish_if_ready(work):
    from matched_deletion_table import build_table

    shared = matched_folder(work, 'llama').parent
    with (shared / '.joint-report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        panel_ids = []
        for model_key in MODELS:
            state = shared / model_key / 'progress.json'
            if not state.is_file() or read(state)['stage'] != 'complete':
                return
            panel_ids.append(read(state)['panel_sha256'])
        status_file = shared / 'joint_report_status.json'
        try:
            if len(set(panel_ids)) != 1:
                raise ValueError('The completed targets refer to different matched panels.')
            out = shared / 'report'
            published = read(status_file) if status_file.is_file() else {}
            if (published.get('status') == 'complete' and published.get('panel_sha256') == panel_ids[0]
                    and all((out / f).is_file() for f in ('counts.json', 'paper_by_budget.csv',
                        'paper_by_dimension_and_span.csv', 'passage_coverage.csv', 'paired_passage_fits.csv'))
                    and read(out / 'counts.json').get('panel_sha256') == panel_ids[0]):
                return out
            save(status_file, dict(status='building', panel_sha256=panel_ids[0]))
            out = build_table(work)
            save(status_file, dict(status='complete', panel_sha256=panel_ids[0]))
            print(f'Three-model tables: {out}', flush=True)
            return out
        except BaseException as error:
            save(status_file, dict(status='failed', error=f'{type(error).__name__}: {error}'))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    parser.add_argument('--status', action='store_true')
    a = parser.parse_args(argv)
    work = a.work_dir.expanduser().resolve()
    if work.is_relative_to(ROOT):
        parser.error('Choose an external results directory.')
    root = matched_folder(work, a.model)
    if a.status:
        print(root)
        for name in ('progress.json', 'report/counts.json'):
            if (root / name).exists():
                print(name, json.dumps(read(root / name), indent=2))
        if not (root / 'progress.json').exists():
            print('No matched run has started.')
        joint_status = root.parent / 'joint_report_status.json'
        if joint_status.is_file():
            print('joint_report_status.json', json.dumps(read(joint_status), indent=2))
        return 0
    root.mkdir(exist_ok=True, parents=True)
    with (root / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another {a.model} matched worker is active. Use --status.')
        flag = root / 'progress.json'
        if flag.is_file() and read(flag).get('stage') == 'complete':
            # Final model outputs are immutable. Retry a failed joint report without loading the model.
            publish_if_ready(work)
            return 0
        try:
            run(work, root, a.model)
        except BaseException as error:
            progress(root, 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=f'{type(error).__name__}: {error}')
            raise
        # A table-building error must preserve both individual completion receipts.
        publish_if_ready(work)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
