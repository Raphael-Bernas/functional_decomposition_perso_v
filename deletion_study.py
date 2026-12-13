"""Run the 8-position token-deletion replication for one pinned paper checkpoint."""
import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import socket
import time

from models import PAPER_MODELS, get_model

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / 'token_decomposition_study_results'


def run_dir(work, model):
    return work / 'runs/deletion-tradeoff-v1' / model


def read(path):
    return json.loads(path.read_text())


def remember(path, data):
    from frontier_store import clean, save
    if path.exists():
        if read(path) != clean(data):
            raise ValueError(f'Cannot resume across different protocols: {path}')
    else:
        save(path, data)


def run(model_name, work, device, batch):
    import numpy as np
    from assets import checkpoint_info, checkpoint_path
    from deletion_core.fit import BASIS, BUDGETS, fit_case
    from deletion_core.games import collect
    from deletion_panel import frozen_panel
    from deletion_report import report
    from frontier_store import save
    from threadpoolctl import threadpool_limits

    out = run_dir(work, model_name)
    out.mkdir(parents=True, exist_ok=True)
    spec = get_model(model_name)
    def progress(stage, **info):
        save(out/'progress.json', dict(stage=stage, model=spec.hub_id, host=socket.gethostname(),
                                       updated=time.time(), **info))
        print(f'{stage} {info}', flush=True)

    with (out/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another worker already owns {out}') from None
        try:
            if version('shapiq') != '1.4.1':
                raise ValueError('This protocol requires shapiq==1.4.1')
            progress('preparing common passage panel')
            manifest = frozen_panel(work)
            remember(out/'manifest.json', manifest)
            config = dict(version=1, model=spec.hub_id, revision=spec.revision,
                          design_size='largest affordable, exhaustive price-only search',
                          manifest_sha256=manifest['sha256'], method_bases=BASIS, budgets=BUDGETS,
                          retention_probability=.8, validation_draws=128, fitting_seed=0,
                          readout='intact top 128 fixed IDs plus OTHER', compact_at=(128,224),
                          requested_device=device, requested_batch_size=batch,
                          package_versions={p:version(p) for p in ('torch','transformers','numpy','shapiq','scipy')})
            remember(out/'protocol.json', config)
            cases = manifest['cases']
            def folder(case):
                return out/'cases'/case['id']/'deletion'
            pending = [c for c in cases if not (folder(c)/'truth.npz').is_file()]
            if pending:
                progress('preparing model', already_collected=len(cases)-len(pending), planned=len(cases))
                from model import NextTokenModel
                path = checkpoint_path(work, model_name, download=True)
                loaded_spec, revision = checkpoint_info(path, model_name)
                model = NextTokenModel(path, device=device, dtype='auto', spec=loaded_spec)
                remember(out/'execution.json', dict(checkpoint=revision, resolved_device=model.device,
                                                     dtype=str(model.dtype)))
                published = len(cases)-len(pending)
                for index, case in enumerate(pending):
                    progress('collecting deletion grid', completed=published+index, planned=len(cases), case=case['id'])
                    collect(model, case, out, batch)
                del model
                import gc
                gc.collect()
                if device=='cuda':
                    import torch
                    torch.cuda.empty_cache()
            # Rebuild small CPU fits directly from the saved model outputs after interruption.
            # The fits file is the last atomic write for each complete passage.
            with threadpool_limits(limits=1):
                for i, case in enumerate(cases):
                    location = folder(case)
                    intervention=read(location/'intervention.json')
                    descriptor=read(location/'condition.json')
                    geom=case['geometry'][model_name]
                    if (intervention['positions'] != geom['positions'] or descriptor['d'] != geom['d']
                            or descriptor['L'] != geom['L']):
                        raise ValueError(f"Tokenizer geometry differs from frozen panel: {case['id']}")
                    with np.load(location/'truth.npz') as data:
                        if not data['complete'] or data['y_local'].shape != (256,129):
                            raise ValueError(f'Invalid truth grid in {location}')
                    if not (location/'fits.csv').exists() and not (location/'excluded.json').exists():
                        progress('fitting and auditing', completed=i, planned=len(cases), case=case['id'])
                        fit_case(location)
                progress('building paper tables', completed=len(cases), planned=len(cases))
                destination = report(out)
            progress('complete', completed=len(cases), planned=len(cases), report=str(destination))
        except BaseException as exc:
            progress('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                     error=f'{type(exc).__name__}: {exc}')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=PAPER_MODELS)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    parser.add_argument('--device', choices=('cuda','mps','cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--status', action='store_true')
    a = parser.parse_args()
    work = a.work_dir.expanduser().resolve()
    if work.is_relative_to(ROOT) or a.batch_size < 1:
        parser.error('Choose an external results directory and a positive batch size.')
    if a.status:
        status = run_dir(work, a.model)/'progress.json'
        print(status.read_text() if status.exists() else f'No progress yet in {status.parent}')
        return
    run(a.model, work, a.device, a.batch_size)


if __name__ == '__main__':
    main()
