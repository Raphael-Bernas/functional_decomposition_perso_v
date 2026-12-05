"""Benchmark token interaction methods on one pinned language model, with resumable results."""

import argparse
from collections import Counter
import fcntl
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import time

import numpy as np

from models import MODEL_NAMES, get_model

ROOT = Path(__file__).resolve().parent
SEED = 917726
TARGET = 'top128_other'
LAWS = ('mask', 'uniform', 'zipf', 'coherent')
GROUPS = ('position', 'word', 'word_type', 'token_id', 'syntax', 'frequency', 'frequency_fixed',
          'frequency_only', 'syntax_fixed', 'function_only', 'agreed', 'agreed_potential',
          'agreed_adjacent', 'agreed_semantic', 'random_matched', 'adaptive_rebuild')
PROFILE = dict(max_positions=6, anchors=8, holdout=4, calibration=8, fraction=5/6)


def clear_checkpoints(directory):
    if directory.is_dir():
        for path in directory.glob('*.json'):
            path.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()


def evaluator_factory(oracle, batch_size):
    def make(cold, target=TARGET):
        if cold:
            oracle.cache.clear()
        before = oracle.counters()
        unique = set()

        def evaluate(points):
            unique.update(row.tobytes() for row in points)
            return np.concatenate([oracle.evaluate(target, points[i:i+batch_size])
                                   for i in range(0, len(points), batch_size)])

        def counters():
            after = oracle.counters()
            return dict(model_rows=after['model_rows']-before['model_rows'],
                        model_batches=after['model_forwards']-before['model_forwards'],
                        model_seconds=after['model_seconds']-before['model_seconds'],
                        unique_inputs=len(unique))
        return evaluate, counters
    return make


def report(out, wheel=None):
    import json
    from compare_report import write_report
    write_report(out)
    if json.loads((out/'plan.json').read_text()).get('schema', 1) >= 2:
        from compare_interpreto import write_interpreto_report
        write_interpreto_report(out, wheel=wheel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODEL_NAMES)
    parser.add_argument('--profile', choices=('study','pilot','smoke'), default='study')
    parser.add_argument('--work-dir', type=Path, default=ROOT.parent/'token_decomposition_study_results')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--lexicon-dir', type=Path)
    parser.add_argument('--timing', choices=('panel','all','shared'), default='panel',
                        help='Use shared for fidelity-only checks without standalone timings')
    parser.add_argument('--coalition-budget', type=int,
                        help='Fixed coalition-query budget for every sampled Shapley order (default varies by order)')
    parser.add_argument('--timing-per-task', type=int, default=2, choices=range(1,10),
                        metavar='1..9', help='Standalone timing prompts per dataset in the study (default 2)')
    parser.add_argument('--max-positions', type=int, default=PROFILE['max_positions'],
                        choices=range(1,9), metavar='1..8', help='Editable positions before grouping (default 6)')
    parser.add_argument('--edit-fraction', type=float, default=PROFILE['fraction'],
                        help='Fraction edited in each non-native donor row (default 5/6)')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--device', choices=('auto','cuda','mps','cpu'), default='auto')
    parser.add_argument('--dtype', choices=('auto','float32','float16','bfloat16'), default='auto')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', action='store_true')
    modes.add_argument('--report', action='store_true')
    args = parser.parse_args()
    args.model = get_model(args.model)
    args.work_dir = args.work_dir.resolve()
    out = (args.run_dir or args.work_dir/'runs'/'interaction-comparison-v2'/args.model.slug/args.profile).resolve()
    if args.status:
        state = out/'progress.json'
        print(state.read_text() if state.exists() else f'No progress recorded in {out}')
        return
    if args.report:
        report(out)
        return
    if out.is_relative_to(ROOT) or args.work_dir.is_relative_to(ROOT) or args.batch_size < 1:
        parser.error('Choose external result storage and a positive batch size')
    if not 0 < args.edit_fraction < 1:
        parser.error('--edit-fraction must be strictly between zero and one')
    if args.coalition_budget is not None and args.coalition_budget < 2:
        parser.error('--coalition-budget must allow at least the two endpoints')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'A comparison already holds the run lock in {out}')
        # Stage the small official sensitivity estimator before spending time on the LM.
        from compare_interpreto import prepare_interpreto
        wheel = prepare_interpreto()
        try:
            run(args, out)
        except (Exception, KeyboardInterrupt) as exc:
            from run import read_json, save_json
            progress_file = out/'progress.json'
            state = read_json(progress_file) if progress_file.exists() else {}
            # A rejected resume plan must not replace the status of an earlier run.
            if state.get('pid') == os.getpid():
                state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                             error=f'{type(exc).__name__}: {exc}', updated_epoch=time.time())
                save_json(progress_file,state)
            raise
    report(out, wheel)


def run(args, out):
    print(f"Preparing {args.model.hub_id} ({args.profile})", flush=True)
    import torch
    import shapiq  # Exclude first-import cost from randomized per-method timings.
    from threadpoolctl import threadpool_limits
    from adapter import ExperimentInterventions, wordnet_path
    from assets import prepare_data, prepare_model, checkpoint_info
    from compare_game import evaluate_condition, METHODS
    from compare_interpreto import VERSION as INTERPRETO_VERSION, WHEEL_SHA256
    from compare_shap import SHAPIQ_VERSION
    from dataset import load_examples, format_example, choice_token_ids, source_manifest
    from lattice import run_search
    from model import NextTokenModel, PromptOracle, resolve_execution
    from run import adaptive_partition, read_json, save_json, save_arrays, seed_for, sha_file

    versions = {k:metadata.version(k) for k in ('numpy','torch','shapiq','spacy','transformers','scipy','en-core-web-sm')}
    if versions['shapiq'] != SHAPIQ_VERSION:
        raise ValueError(f'Install requirements-compare.txt for shapiq {SHAPIQ_VERSION}')
    spec = args.model
    assets = args.work_dir
    weights = args.model_dir or assets/'models'/spec.slug
    legacy_qwen = assets/'models'/'qwen3.5-0.8b'
    if args.model_dir is None and spec.slug=='qwen' and not weights.exists() and (legacy_qwen/'revision.json').exists():
        weights = legacy_qwen
    lexicons = args.lexicon_dir or Path.home()/'.cache/token-decomposition-study/lexicons'
    data = assets/'data'
    prepare_model(weights, spec)
    prepare_data(data, lexicons)
    os.environ['NLTK_DATA'] = str(lexicons)
    _, fingerprint = checkpoint_info(weights, spec.slug)
    sources = source_manifest(data)
    if not all(s['matches_pinned_source'] for s in sources.values()):
        raise ValueError('Dataset fingerprint mismatch')
    device, dtype = resolve_execution(args.device, args.dtype, spec)
    device_name = (torch.cuda.get_device_name(torch.cuda.current_device()) if device=='cuda'
                   else platform.machine()+' '+platform.system())
    examples = load_examples(data,9,SEED)
    by_task = {}
    for example in examples:
        by_task.setdefault(example.task,[]).append(example)
    panel_size = args.timing_per_task if args.profile == 'study' else 1
    timing_panel = [ex for items in by_task.values()
                    for ex in sorted(items,key=lambda ex:seed_for(SEED,'timing',ex.stable_id))[:panel_size]]
    timed = {ex.stable_id for ex in timing_panel}
    groups = GROUPS
    laws = LAWS
    if args.profile=='pilot':
        examples, groups = timing_panel, ('position','syntax','agreed')
    elif args.profile=='smoke':
        examples, groups, laws = examples[:1], ('position',), ('coherent',)
        timed = {examples[0].stable_id}
    else:
        # Alternate measurement modes early enough to estimate their different costs.
        shared = [ex for ex in examples if ex.stable_id not in timed]
        examples = timing_panel[:1] + shared[:1] + timing_panel[1:] + shared[1:]
    if args.timing == 'shared':
        timed = set()
    jobs_total = len(examples)*len(groups)*len(laws)
    bank_profile = dict(PROFILE, max_positions=args.max_positions, fraction=args.edit_fraction)
    files = ('compare.py','compare_game.py','compare_sobol.py','compare_shap.py','compare_shap_sampled.py',
             'compare_interpreto.py','lattice.py','metrics.py',
             'run.py','model.py','dataset.py','adapter.py','interventions.py','assets.py','models.py')
    plan = dict(schema=2, profile=args.profile, model=spec.hub_id, checkpoint=fingerprint, seed=SEED,
                target=TARGET, banks=bank_profile, laws=list(laws), groupings=list(groups), orders=list(range(1,6)),
                methods=list(METHODS), coalition_budget=args.coalition_budget,
                interpreto={'version':INTERPRETO_VERSION, 'wheel_sha256':WHEEL_SHA256},
                cases=[ex.stable_id for ex in examples], timing=args.timing, timed_panel=sorted(timed),
                software=versions, sources=sources, wordnet=sha_file(wordnet_path()),
                frequency=sha_file(data/'wikitext_train.parquet'), code={f:sha_file(ROOT/f) for f in files},
                device=device, hardware=device_name, dtype=str(dtype), batch_size=args.batch_size,
                jobs_total=jobs_total)
    manifest = out/'plan.json'
    if manifest.exists() and read_json(manifest)!=plan:
        raise ValueError('Existing comparison has another plan, software version or device. Use its original settings or a new --run-dir.')
    save_json(manifest, plan)
    finished_files = list(out.glob('cases/*/jobs/*.json'))
    done = len(finished_files)
    for path in finished_files:
        clear_checkpoints(path.parent.parent/'partial'/path.stem)
    def progress(status, **extra):
        save_json(out/'progress.json', dict(status=status, jobs_completed=done,
                  jobs_total=jobs_total, updated_epoch=time.time(), pid=os.getpid(), **extra))
    if done == jobs_total:
        progress('complete')
        return
    progress('loading_model')
    model = NextTokenModel(weights,device,str(dtype).removeprefix('torch.'),spec)
    adapter = ExperimentInterventions(model,data)
    timing_counts = Counter()
    timing_seconds = Counter()
    expected = Counter()
    for example in examples:
        mode = 'standalone' if args.timing=='all' or example.stable_id in timed else 'shared'
        expected[mode] += len(laws)*len(groups)
        for file in (out/'cases'/example.stable_id/'jobs').glob('*.json'):
            job = read_json(file)
            timing_counts[mode] += 1
            timing_seconds[mode] += job['wall_seconds']
    with threadpool_limits(limits=1, user_api='blas'):
        for example in examples:
            case = out/'cases'/example.stable_id
            mode = 'standalone' if args.timing=='all' or example.stable_id in timed else 'shared'
            if all((case/'jobs'/f'{law}--{g}.json').exists() for law in laws for g in groups):
                continue
            formatted = format_example(example)
            encoded = model.tokenizer(formatted.text, add_special_tokens=False, return_offsets_mapping=True)
            native = np.asarray(encoded.input_ids)
            oracle = PromptOracle(model,native,choice_token_ids(model.tokenizer,formatted),example.correct,targets={TARGET})
            make = evaluator_factory(oracle,args.batch_size)
            save_json(case/'native.json', dict(case_id=example.stable_id, task=example.task, text=formatted.text,
                offsets=encoded.offset_mapping, input_ids=native, focus_token=oracle.native['top1_text'],
                gold_label=formatted.correct_label, model_label=formatted.labels[oracle.native['constrained_prediction']],
                model=oracle.native, mutable_span=formatted.mutable_span))
            prepared = adapter.prepare(formatted,bank_profile,SEED)
            for law in laws:
                if all((case/'jobs'/f'{law}--{g}.json').exists() for g in groups):
                    continue
                banks = fresh = None
                if prepared.active:
                    key = seed_for(SEED,example.stable_id,'comparison')
                    banks, audit = adapter.bank(prepared,law,bank_profile,key)
                    fresh, audit_fresh = adapter.bank(prepared,law,bank_profile,seed_for(key,'audit'))
                    save_arrays(case/'banks'/f'{law}.npz',**banks,audit_anchors=fresh['anchors'])
                    save_json(case/'banks'/f'{law}.json',dict(fit=audit, audit=audit_fresh))
                for grouping in groups:
                    target = case/'jobs'/f'{law}--{grouping}.json'
                    if target.exists():
                        continue
                    started = time.monotonic()
                    common = dict(case_id=example.stable_id, task=example.task, law=law, grouping=grouping, timing_mode=mode)
                    def update(step=0,total=0):
                        progress('running', **common, method_orders_done=step, method_orders_total=total)
                    update()
                    seed = seed_for(SEED,example.stable_id,law,grouping)
                    setup = 0.
                    setup_cost = {}
                    partition = ()
                    if banks is not None:
                        begin = time.monotonic()
                        ev, counts = make(True, 'choice_probability' if grouping!='adaptive_rebuild' else TARGET)
                        if grouping == 'adaptive_rebuild':
                            positions = [(i,) for i in prepared.active]
                            probe = run_search(banks['anchors'],positions,ev,reference_cutoff=True,
                                               max_nodes=None,batch_size=args.batch_size)
                            partition, _ = adaptive_partition(probe | {'groups':positions,'job':{'id':TARGET}})
                        else:
                            # Calibrated arms include the complete cost of their own choice-output calibration.
                            partition, _ = adapter.groups(prepared,banks['calibration'],grouping,ev,seed,
                                                          lambda:None,args.batch_size)
                        setup, setup_cost = time.monotonic()-begin, counts()
                    common.update(groups=partition,group_count=len(partition),setup_seconds=setup,setup_cost=setup_cost)
                    if partition:
                        restricted = adapter.sampler.restrict(prepared,banks,partition)
                        audit_bank = adapter.sampler.restrict(prepared,{'anchors':fresh['anchors']},partition)['anchors']
                        anchor_keys = {row.tobytes() for row in restricted['anchors']}
                        audit_keys = {row.tobytes() for row in audit_bank}
                        common['background_overlap'] = dict(fit_unique=len(anchor_keys),audit_unique=len(audit_keys),
                                                           shared_unique=len(anchor_keys & audit_keys))
                        recipients = np.vstack((native[None,:],restricted['holdout']))
                        seed_geometry = seed_for(SEED,example.stable_id,partition)
                        partial = case/'partial'/target.stem
                        completed = {}
                        for partial_file in partial.glob('*.json'):
                            row = read_json(partial_file)
                            completed[row['method'],row['order']] = row
                        def checkpoint(row, step, total):
                            save_json(partial/f"{row['method']}-{row['order']}.json",row)
                            update(step,total)
                        result = evaluate_condition(restricted['anchors'],recipients,audit_bank,partition,make,
                                                    mode,args.batch_size,seed_geometry,checkpoint=checkpoint,completed=completed,
                                                    coalition_budget=args.coalition_budget)
                        common.update(result,status='complete')
                    else:
                        common.update(status='no_editable_groups',rows=[])
                    common['wall_seconds'] = time.monotonic()-started
                    save_json(target,common)
                    if partition:
                        clear_checkpoints(partial)
                    done += 1
                    timing_counts[mode] += 1
                    timing_seconds[mode] += common['wall_seconds']
                    print(f'{done}/{jobs_total}  {example.task}  {law}  {grouping}  {common["wall_seconds"]:.1f}s  ({mode})', flush=True)
                    means = {k:timing_seconds[k]/n for k,n in timing_counts.items() if n}
                    eta = (sum((n-timing_counts[k])*means[k] for k,n in expected.items())
                           if all(k in means for k in expected) else None)
                    progress('running',mean_job_seconds=means,estimated_remaining_seconds=eta)
    progress('complete')


if __name__ == '__main__':
    main()
