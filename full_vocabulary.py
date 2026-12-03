"""Run full-vocabulary companions to the completed three-model top-k study."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path

from launch import main as launch, status
from models import MODELS


ROOT = Path(__file__).resolve().parent
REFERENCE_NAMES = {'qwen': 'study-v1', 'llama': 'llama-study', 'gemma': 'gemma-study-deel13'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT.parent / 'token_decomposition_study_results')
    for name in REFERENCE_NAMES:
        parser.add_argument(f'--{name}-reference', type=Path, help='Completed run or exported reference archive')
    parser.add_argument('--only', choices=tuple(REFERENCE_NAMES), nargs='+', default=tuple(REFERENCE_NAMES))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--hours', type=float, default=22., help='Deadline in hours per model')
    parser.add_argument('--scratch-dir', type=Path, help='Local disk for temporary component spill')
    parser.add_argument('--lexicon-dir', type=Path)
    parser.add_argument('--pilot-prompts', type=int, help='Run only the first N matched prompts for a timing pilot')
    parser.add_argument('--status', action='store_true', help='Show progress for each requested model')
    args = parser.parse_args(argv)
    work = args.work_dir.resolve()
    run_name = f'full-vocabulary-pilot-{args.pilot_prompts}' if args.pilot_prompts else 'full-vocabulary'
    results = work / 'runs' / run_name
    if work.is_relative_to(ROOT):
        parser.error('Choose an external work directory')
    if args.status:
        print(json.dumps({name: status(results / name) for name in dict.fromkeys(args.only)}, indent=2))
        return 0
    if not isfinite(args.hours) or not 0 < args.hours <= 24:
        parser.error('--hours must be greater than zero and at most 24')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.pilot_prompts is not None and args.pilot_prompts < 1:
        parser.error('--pilot-prompts must be positive')

    from assets import prepare_data, prepare_model
    from full_reference import open_reference

    cache = work / 'lexicons'
    if not (cache / 'corpora/wordnet.zip').is_file():
        cache = Path.home() / '.cache/token-decomposition-study/lexicons'
    lexicons = (args.lexicon_dir or cache).resolve()
    if lexicons.is_relative_to(ROOT) or (args.scratch_dir and args.scratch_dir.resolve().is_relative_to(ROOT)):
        parser.error('Choose external cache and scratch directories')

    config = ROOT / 'configs/study.json'
    expected = json.loads(config.read_text())
    selected = {}
    try:
        # Validate all sources before spending time staging models or running fits.
        for name in dict.fromkeys(args.only):
            bundle = work / 'references' / f'{name}-topk.tar.gz'
            path = getattr(args, f'{name}_reference') or (bundle if bundle.is_file() else
                                                          work / 'runs' / REFERENCE_NAMES[name])
            reference = open_reference(path)
            if reference.plan['model']['model'] != MODELS[name].hub_id or reference.plan['config'] != expected:
                raise ValueError(f'{path} does not match the pinned {name} full study')
            if args.pilot_prompts and args.pilot_prompts > len(reference.cases):
                raise ValueError('--pilot-prompts exceeds the reference prompt count')
            selected[name] = (path, reference.device['dtype'].removeprefix('torch.'), reference.fingerprint)
        prepare_data(work / 'data', lexicons)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    os.environ['NLTK_DATA'] = str(lexicons)
    failures = []
    for name, (reference_path, dtype, fingerprint) in selected.items():
        run_dir = results / name
        finished = run_dir / 'progress.json'
        if finished.is_file() and json.loads(finished.read_text()).get('status') == 'complete':
            saved = json.loads((run_dir / 'plan.json').read_text())
            if saved.get('full_vocabulary_reference', {}).get('fingerprint') != fingerprint:
                raise ValueError(f'The completed run in {run_dir} has a different reference')
            print(f'{name} already complete in {run_dir}', flush=True)
            continue
        model_dir = work / 'models' / name
        historical_qwen = work / 'models/qwen3.5-0.8b'
        if name == 'qwen' and not model_dir.exists() and historical_qwen.is_dir():
            model_dir = historical_qwen
        print(f'Starting full-vocabulary {name} in {run_dir}', flush=True)
        try:
            prepare_model(model_dir, MODELS[name])
        except (OSError, RuntimeError, ValueError) as error:
            print(f'{name} asset preparation failed: {error}', flush=True)
            failures.append(name)
            continue
        command = [
            '--model', name, '--model-dir', str(model_dir), '--data-dir', str(work / 'data'),
            '--config', str(config), '--results-dir', str(run_dir),
            '--device', args.device, '--dtype', dtype, '--hours', str(args.hours),
            '--reference-run', str(reference_path.resolve()),
        ]
        for option, value in (('--batch-size', args.batch_size), ('--reference-limit', args.pilot_prompts),
                              ('--scratch-dir', args.scratch_dir)):
            if value is not None:
                command.extend((option, str(value)))
        code = launch(command)
        if code in (130, 143):
            return code
        if code:
            failures.append(name)

    if failures:
        print(f'Incomplete models: {", ".join(failures)}. Repeat the command to resume.', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
