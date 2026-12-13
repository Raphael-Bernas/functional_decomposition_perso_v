"""Duration-scaled token deletion study for the pinned Qwen3.5-2B and Llama-3.2-1B-Instruct checkpoints."""
import argparse
from collections import defaultdict
import fcntl
import json
from importlib.metadata import version
from pathlib import Path
import socket
import sys
import time

from deletion_extended_plan import HARD_SECONDS, RunWindow, prior_seconds
from deletion_study import ROOT, WORK, remember
from frontier_store import save
from models import get_model
from paper_run import bounded, child_watchdog


MODELS = ('qwen2b', 'llama')
SEEDS = (0, 1)


def run_folder(work, model_key='qwen2b'):
    return work / 'runs/deletion-extended-v1' / model_key


def read(path):
    return json.loads(path.read_bytes())


def progress(root, stage, **fields):
    entry = dict(stage=stage, host=socket.gethostname(), updated=time.time(), **fields)
    save(root/'progress.json', entry)
    print(json.dumps(entry), flush=True)


def worker(work, root, batch, hard_end, model_key='qwen2b'):
    from assets import checkpoint_info, checkpoint_path
    from deletion_core.games import collect
    from deletion_extended_fit import fit_extended_case
    from deletion_extended_panel import frozen_queue, DIMENSIONS
    from deletion_extended_report import report_extended
    from frontier_proxy import warm_proxy
    from model import NextTokenModel
    from threadpoolctl import threadpool_limits

    if version('shapiq') != '1.4.1' or warm_proxy() != '1.9.0':
        raise ValueError('Run ./setup_deletion.sh to install the two publication estimator environments.')
    spec = get_model(model_key)
    progress(root, 'loading model on CUDA', model=spec.hub_id)
    path = checkpoint_path(work, model_key, download=True)
    loaded, revision = checkpoint_info(path, model_key)
    model = NextTokenModel(path, device='cuda', dtype='auto', spec=loaded)
    progress(root, 'preparing the outcome-blind passage queue')
    if model_key == 'llama':
        from deletion_extended_panel import frozen_llama_queue
        manifest = frozen_llama_queue(work, root, model.tokenizer)
    else:
        manifest = frozen_queue(work, root, model.tokenizer)
    cases = manifest['cases']
    remember(root/'protocol.json', dict(model=spec.manifest(), queue_sha256=manifest['sha256'],
             dimensions=DIMENSIONS, seeds=SEEDS, retain_probability=.8, local_gold='all masks',
             readout='intact top 128 + OTHER', batch_request=batch, dtype=str(model.dtype),
             package_versions={p:version(p) for p in ('torch','transformers','numpy','shapiq','scipy')},
             code_version=1, hours=dict(minimum_goal=6,target=7,hard=8)))
    remember(root/'execution.json', dict(revision=revision, device=model.device, dtype=str(model.dtype)))
    prior = prior_seconds(work/'runs/deletion-tradeoff-v1'/model_key, model_key)
    window = RunWindow(hard_end, model_key)
    durations = defaultdict(list)
    completed = 0
    stop = 'frozen_queue_exhausted'
    last_report = time.monotonic()
    with threadpool_limits(limits=1):
        for case in cases:
            cid, d = case['id'], case['d']
            parent = root/'cases'/cid
            done = parent/'done.json'
            if done.is_file():
                rec = read(done)
                if rec['case'] != cid or rec['d'] != d or rec['seeds'] != list(SEEDS):
                    raise ValueError(f'Inconsistent completed passage receipt in {done}')
                if rec['full_timing']:
                    durations[d].append(rec['seconds'])
                completed += 1
                continue
            decision = window.decision(d, durations, prior)
            save(root/'forecast.json', dict(decision, prior_one_seed_seconds=prior, queue_size=len(cases),
                                           matched_passages_complete=completed, observed_by_d={k:len(v) for k,v in durations.items()}))
            if not decision['start']:
                stop = decision['reason']
                break
            started = time.monotonic()
            source = parent/'deletion'
            cached = (source/'truth.npz').exists()
            progress(root,'collecting deletion grid', case=cid, d=d, completed=completed, next_passage_seconds=round(decision['estimated_seconds']))
            collect(model, case, root, batch)
            recorded = read(source/'intervention.json')
            descriptor = read(source/'condition.json')
            if recorded['positions'] != case['positions'] or descriptor['d'] != d or descriptor['L'] != case['L']:
                raise ValueError(f'Token geometry changed for {cid}')
            for replicate in SEEDS:
                dest = parent/f'seed-{replicate}'
                progress(root,'fitting all methods', case=cid, d=d, replicate=replicate, completed=completed)
                result = fit_extended_case(source, dest, replicate=replicate, include_proxy=True)
                if (result['case'],result['d'],result['replicate']) != (cid,d,replicate) or result['status'] not in ('ok','excluded'):
                    raise ValueError(f'Incomplete fit receipt for {cid}, seed {replicate}')
                if result['status'] == 'ok' and (len(result['fits']) != 7*8 or len({
                    (r['method'],r['budget']) for r in result['fits']}) != 7*8):
                    raise ValueError(f'Missing method or budget for {cid}, seed {replicate}')
            elapsed = time.monotonic()-started
            save(done, dict(case=cid,d=d,span_kind=case['span_kind'],task=case['task'],seeds=SEEDS,
                            seconds=elapsed, full_timing=not cached))
            if not cached:
                durations[d].append(elapsed)
            completed += 1
            if completed == len(DIMENSIONS) or time.monotonic()-last_report >= 1800:
                progress(root, 'writing interim tables', completed=completed)
                report_extended(root)
                last_report = time.monotonic()
    progress(root,'writing final tables',completed=completed,reason=stop)
    report_extended(root)
    if not completed:
        raise RuntimeError(f'No complete passage was available for reporting ({stop}).')
    progress(root,'complete',completed=completed,queue_size=len(cases),reason=stop)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='qwen2b')
    p.add_argument('--work-dir', type=Path, default=WORK)
    p.add_argument('--batch-size',type=int,default=16)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--status',action='store_true')
    group.add_argument('--report',action='store_true',help='Rebuild tables for all committed passage pairs')
    group.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    work = a.work_dir.expanduser().resolve()
    root = run_folder(work, a.model)
    if work.is_relative_to(ROOT) or a.batch_size < 1:
        p.error('Choose an external results directory and a positive batch size.')
    if a.status:
        print(root)
        for name in ('clock.json','progress.json','forecast.json','report/counts.json'):
            path = root/name
            if path.exists():
                print(name, path.read_text())
        if not (root/'clock.json').exists():
            print('No timed run has started.')
        return 0
    if a.worker:
        hard_end = child_watchdog()
        try:
            worker(work,root,a.batch_size,hard_end,a.model)
        except Exception as error:
            progress(root,'failed',error=f'{type(error).__name__}: {error}')
            raise
        return 0
    if a.report:
        from deletion_extended_report import report_extended
        print(report_extended(root))
        return 0
    root.mkdir(exist_ok=True,parents=True)
    with (root/'.supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f'Another extended {a.model} worker is active. Use --status.')
        clock = root/'clock.json'
        if clock.exists() and read(clock)['status']=='complete' and (root/'progress.json').is_file() and read(root/'progress.json')['stage']=='complete':
            print('This extended study already completed.',root)
            return 0
        cmd = [sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model',a.model,'--work-dir',str(work),'--batch-size',str(a.batch_size)]
        return bounded(cmd,clock,HARD_SECONDS,lock)


if __name__ == '__main__':
    raise SystemExit(main())
