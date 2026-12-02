"""Prepare and run the complete study for one pinned model."""

import argparse
from math import isfinite
import os
from pathlib import Path

from launch import main as launch
from models import MODEL_NAMES, get_model


ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODEL_NAMES)
    parser.add_argument('--profile', choices=('study', 'pilot', 'smoke'), default='study')
    parser.add_argument('--work-dir', type=Path, default=ROOT.parent / 'token_decomposition_study_results',
                        help='External storage for models, datasets and results')
    parser.add_argument('--run-dir', type=Path, help='Override the external result directory')
    parser.add_argument('--lexicon-dir', type=Path, help='External WordNet cache, defaults to a per-user cache')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    parser.add_argument('--dtype', choices=('auto', 'float16', 'bfloat16', 'float32'), default='auto')
    parser.add_argument('--batch-size', type=int, help='Override inference batch size for available GPU memory')
    parser.add_argument('--hours', type=float, default=22., help='Per-launch time limit, up to 24 hours')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='Stage assets for an offline compute node')
    modes.add_argument('--status', action='store_true', help='Read the latest progress')
    args = parser.parse_args(argv)

    spec = get_model(args.model)
    work = args.work_dir.resolve()
    run = (args.run_dir or work / 'runs' / f'{spec.slug}-{args.profile}').resolve()
    lexicons = (args.lexicon_dir or Path.home() / '.cache/token-decomposition-study/lexicons').resolve()
    if any(path.is_relative_to(ROOT) for path in (work, run, lexicons)):
        parser.error('Choose storage paths outside the code directory')
    if args.status:
        return launch(['--status', '--results-dir', str(run)])
    if not isfinite(args.hours) or not 0 < args.hours <= 24:
        parser.error('--hours must be greater than zero and at most 24')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')

    if not args.prepare_only:
        from spacy.util import is_package
        from model import resolve_execution

        if not is_package('en_core_web_sm'):
            parser.error('Install the parser with python -m spacy download en_core_web_sm')
        try:
            resolve_execution(args.device, args.dtype, spec)
        except RuntimeError as error:
            parser.error(str(error))

    from assets import prepare_data, prepare_model

    models = work / 'models' / spec.slug
    data = work / 'data'
    print(f'Preparing {spec.hub_id} at {spec.revision}', flush=True)
    try:
        prepare_model(models, spec)
        prepare_data(data, lexicons)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    if args.prepare_only:
        return 0
    os.environ['NLTK_DATA'] = str(lexicons)
    command = [
        '--model', spec.slug, '--model-dir', str(models), '--data-dir', str(data),
        '--config', str(ROOT / 'configs' / f'{args.profile}.json'), '--results-dir', str(run),
        '--device', args.device, '--dtype', args.dtype, '--hours', str(args.hours),
    ]
    if args.batch_size is not None:
        command.extend(['--batch-size', str(args.batch_size)])
    return launch(command)


if __name__ == '__main__':
    raise SystemExit(main())
