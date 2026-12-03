"""Resumable worker for a dataset study of anchored lattice search."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
from itertools import zip_longest
from pathlib import Path
import json
import os
import platform
import signal
import tempfile
import time

import numpy as np
import torch

from dataset import choice_token_ids, format_example, load_examples, source_manifest
from assets import WIKITEXT_SHA, WORDNET_SHA, checkpoint_info
from lattice import _project, run_search
from metrics import score_reconstruction
from model import NextTokenModel, PromptOracle, TARGETS, resolve_execution
from models import MODEL_NAMES


ARRAYS = ('anchor_truth', 'anchor_prediction', 'holdout_truth', 'holdout_prediction')
TOP_WIDTHS = (5, 16, 32, 64, 128)
JOB_FIELDS = ('profile', 'law', 'grouping', 'target', 'epsilon', 'cutoff', 'exhaustive')
FULL_VECTOR_CACHE_MIB = 4096
FULL_COMPONENT_RAM_MIB = 6144


def atomic_write(path, write, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, default=json_value, allow_nan=False), 'w')


def save_arrays(path, **arrays):
    atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays), 'wb')


def read_json(path):
    return json.loads(path.read_text())


def sha_file(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def seed_for(*parts):
    return int.from_bytes(sha256(json.dumps(parts).encode()).digest()[:8], 'little')


def conditions(config, task_index):
    jobs = {}
    for panel in config['panels']:
        if task_index >= panel.get('per_task', config['per_task']):
            continue
        for law in panel['laws']:
            for grouping in panel['groupings']:
                for target in panel['targets']:
                    job = dict(profile=panel.get('profile', 'main'), law=law, grouping=grouping, target=target,
                               epsilon=panel.get('epsilon', .05), cutoff=panel.get('cutoff', True),
                               exhaustive=panel.get('exhaustive', False))
                    key = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
                    jobs.setdefault(key, job | {'id': key, 'panels': []})['panels'].append(panel['name'])
    return list(jobs.values())


def full_vocabulary_conditions(case):
    """Create one full-vocabulary fit for each condition with a prior top-k fit."""
    jobs = {}
    targets = {f'top{k}_other' for k in TOP_WIDTHS}
    for reference_job in case['conditions']:
        if reference_job['target'] not in targets:
            continue
        job = {key: reference_job[key] for key in JOB_FIELDS}
        job['target'] = 'full_probability'
        key = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
        matched = jobs.setdefault(key, job | {'id': key, 'panels': [], 'reference_jobs': {}})
        matched['reference_jobs'][reference_job['target']] = reference_job['id']
        matched['panels'] = list(dict.fromkeys(matched['panels'] + reference_job['panels']))
    # Nearby jobs share full-width oracle rows, so keep each donor bank contiguous.
    return sorted(jobs.values(), key=lambda job: (job['profile'], job['law']))


def paired_output_scores(arrays, top_ids):
    """Score one full-output reconstruction on each frozen top-k projection."""
    result = {}
    for k in TOP_WIDTHS:
        indices = top_ids[:k]
        split_scores = {}
        for split in ('anchor', 'holdout', 'native'):
            source = 'anchor' if split == 'native' else split
            if source + '_truth' not in arrays:
                continue
            truth = arrays[source+'_truth']
            prediction = arrays[source+'_prediction']
            if split == 'native':
                truth, prediction = truth[:1], prediction[:1]
            actual, estimate = _project(truth, indices), _project(prediction, indices)
            split_scores[split] = score_reconstruction(
                actual, estimate, kind='probability', decision_indices=range(k),
            ) | {
                'true_top1_in_frozen_list': float(np.isin(truth.argmax(axis=1), indices).mean()),
                'mean_other_mass': float(actual[:, -1].mean()),
            }
        result[f'top{k}_other'] = split_scores
    return result


def output_indices(target, oracle):
    if target in ('choice_probability', 'choice_shift'):
        choices = list(range(oracle.choice_count))
        return choices, choices, oracle.gold
    if target == 'full_probability':
        return list(dict.fromkeys(oracle.top_ids[:32] + oracle.native['choice_ids'])), None, oracle.gold_id
    if target in ('gold_log_odds', 'entropy'):
        return [0], None, None
    if target.startswith('top') and target.endswith('_other'):
        width = int(target[3:].split('_')[0])
        return list(range(min(width, 32))) + [width], list(range(width)), None
    if target in ('top32_log_probability', 'top32_centered_logit'):
        return list(range(32)), list(range(32)), None
    return list(range(33)), list(range(32)), None


def differences(before, after):
    return {name: after[name] - value for name, value in before.items()}


def bank_geometry(anchors, holdout, groups):
    def max_group_disagreement(rows):
        mismatches = np.zeros((len(rows), len(anchors)), dtype=np.int16)
        for group in groups:
            left, right = rows[:, group], anchors[:, group]
            mismatches += np.any(left[:, None, :] != right[None, :, :], axis=2)
        return int(mismatches.max())

    return dict(
        max_anchor_pair_group_disagreement=max_group_disagreement(anchors),
        max_holdout_anchor_group_disagreement=max_group_disagreement(holdout),
        varied_token_positions=int(np.any(anchors != anchors[0], axis=0).sum()),
        mean_anchor_token_edits=float(np.sum(anchors[1:] != anchors[0]) / (len(anchors)-1)),
        mean_holdout_token_edits=float(np.sum(holdout != anchors[0]) / len(holdout)),
    )


def condition_summary(result):
    keys = ('status', 'reason', 'search_seconds', 'total_seconds', 'maximum_order', 'computed_nodes',
            'retained_nodes', 'expanded_nodes', 'training', 'cost', 'scores', 'group_count')
    return {key: result.get(key) for key in keys}


def adaptive_partition(result):
    """Rebuild the lattice after one merge informed by a retained pair."""
    groups = [tuple(group) for group in result['groups']]
    variance = (result.get('training') or {}).get('variance', 0)
    if variance:
        pairs = [event for event in result['trace'] if event['order'] == 2 and event['retained']
                 and event['energy'] >= .05 * variance]
    else:
        pairs = []
    best = max(pairs, key=lambda event: event['potential'], default=None)
    if best is not None:
        selected = [group for index, group in enumerate(groups) if best['mask'] & (1 << index)]
        groups = [group for group in groups if group not in selected] + [sum(selected, ())]
    return groups, dict(
        method='adaptive_rebuild', merge=best, pair_energy_threshold_fraction=.05,
        probe=result['job']['id'], probe_search_seconds=result['search_seconds'],
        probe_search=result['search'], scored_on='anchor_rows',
    )


def run(args):
    from adapter import ExperimentInterventions, wordnet_path
    import spacy
    import transformers

    config = read_json(args.config)
    reference = None
    if args.reference_run is not None:
        from full_reference import open_reference
        reference = open_reference(args.reference_run)
        if reference.plan['config'] != config:
            raise ValueError('The configuration differs from the completed top-k study')
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    output = args.results_dir.resolve()
    repo = Path(__file__).resolve().parent
    if output.is_relative_to(repo):
        raise ValueError('Pass an external results directory')
    output.mkdir(parents=True, exist_ok=True)
    if not 0 < args.deadline_epoch - time.time() <= 24 * 3600 + 1:
        raise ValueError('Set a future deadline within 24 hours')
    deadline = time.monotonic() + args.deadline_epoch - time.time()
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def guard():
        if stopped or time.monotonic() >= deadline:
            raise TimeoutError('Worker interrupted or global deadline reached')

    examples = load_examples(args.data_dir, config['per_task'], config['seed'])
    source = source_manifest(args.data_dir)
    if not all(item['matches_pinned_source'] for item in source.values()):
        raise ValueError('Benchmark files do not match the pinned sources')
    spec, model_info = checkpoint_info(args.model_dir, args.model)
    default_dtype = config.get('dtype', 'float16') if spec.slug == 'qwen' else 'auto'
    if reference is not None:
        if any(model_info.get(key) != value for key, value in reference.plan['model'].items()):
            raise ValueError('The model checkpoint differs from the completed top-k study')
        default_dtype = reference.device['dtype'].removeprefix('torch.')
    device, dtype = resolve_execution(args.device, args.dtype or default_dtype, spec)
    dtype_name = str(dtype).removeprefix('torch.')
    if reference is not None and dtype_name != default_dtype:
        raise ValueError(f'The top-k comparator used {default_dtype}. Use the same dtype for full vocabulary.')
    frequency_sha = sha_file(args.data_dir / 'wikitext_train.parquet')
    if frequency_sha != WIKITEXT_SHA:
        raise ValueError('Unexpected token-frequency reference corpus')
    lexicon_sha = sha_file(wordnet_path())
    if lexicon_sha != WORDNET_SHA:
        raise ValueError('Unexpected WordNet archive. Run study.py to prepare the pinned archive.')
    if reference is not None:
        expected_sources = dict(data=source, wikitext_sha256=frequency_sha, wordnet_sha256=lexicon_sha)
        if any(reference.plan[key] != value for key, value in expected_sources.items()):
            raise ValueError('The data fingerprints differ from the completed top-k study')
    plan = dict(
        schema=2, config=config, data=source, wikitext_sha256=frequency_sha, model=model_info,
        wordnet_sha256=lexicon_sha,
        code={name: sha_file(repo / name) for name in
              ('adapter.py', 'assets.py', 'dataset.py', 'interventions.py', 'lattice.py', 'metrics.py',
               'model.py', 'models.py', 'run.py')},
        runtime=dict(python=platform.python_version(), torch=torch.__version__, requested_device=args.device,
                     device=device, dtype=dtype_name,
                     accelerator=torch.cuda.get_device_name(device) if device == 'cuda' else device,
                     numpy=np.__version__, transformers=transformers.__version__, spacy=spacy.__version__,
                     spacy_model=spacy.info('en_core_web_sm')['version']),
    )
    if reference is None:
        cases = []
        per_task = {}
        for example in examples:
            index = per_task.get(example.task, 0)
            per_task[example.task] = index + 1
            cases.append((example, conditions(config, index)))
        # Alternate ordinary and extension-rich rounds while keeping tasks interleaved.
        rounds = [cases[i:i+len(per_task)] for i in range(0, len(cases), len(per_task))]
        split = (len(rounds) + 1) // 2
        cases = [case for pair in zip_longest(rounds[split:], rounds[:split], fillvalue=())
                 for group in pair for case in group]
    else:
        by_id = {example.stable_id: example for example in examples}
        if set(by_id) != set(reference.cases):
            raise ValueError('The prompt IDs differ from the completed top-k study')
        references = list(reference.cases.values())
        cases = [(by_id[case['id']], full_vocabulary_conditions(case))
                 for case in references[:args.reference_limit]]
        if not cases or any(not jobs for _, jobs in cases):
            raise ValueError('The reference is missing matching top-k conditions')
        plan['full_vocabulary_reference'] = dict(
            fingerprint=reference.fingerprint, device=reference.device, runtime=reference.plan['runtime'],
            archived_coordinates=list(TOP_WIDTHS), cache_mib=FULL_VECTOR_CACHE_MIB,
            component_ram_mib=FULL_COMPONENT_RAM_MIB,
        )
        plan['code']['full_reference.py'] = sha_file(repo / 'full_reference.py')
    plan['cases'] = [{'id': example.stable_id, 'task': example.task, 'conditions': jobs} for example, jobs in cases]
    manifest = output / 'plan.json'
    if manifest.exists() and read_json(manifest) != plan:
        raise ValueError('This directory contains a different experiment plan. Use a fresh results directory.')
    if not manifest.exists():
        save_json(manifest, plan)

    started = time.monotonic()
    size = sum(len(jobs) for _, jobs in cases)
    completed = sum((output / 'cases' / case.stable_id / 'jobs' / (job['id']+'.json')).exists()
                    for case, jobs in cases for job in jobs)
    completed_before = completed
    finished_ids = {example.stable_id for example, _ in cases
                    if (output / 'cases' / example.stable_id / 'complete.json').exists()}
    completed_cases = len(finished_ids)
    forecast_path = output / 'forecast.json'
    forecast = read_json(forecast_path) if forecast_path.is_file() else {}
    forecast_weights = {case['case']: case['estimated_model_seconds']['second_order']
                        for case in forecast.get('cases', []) if case.get('estimated_model_seconds')}
    if forecast.get('model', model_info) != model_info:
        forecast_weights = {}
    weighted_eta = set(forecast_weights) == {case.stable_id for case, _ in cases}
    work_seconds, observed_seconds = 0., 0.
    current_job, last_write = None, 0.

    def progress(status='running', detail=None, force=False):
        nonlocal last_write
        now = time.monotonic()
        if not force and now - last_write < 5:
            return
        elapsed = now - started
        new_jobs = completed - completed_before
        eta = (elapsed / new_jobs) * (size - completed) if new_jobs else None
        if weighted_eta:
            rate = (900 + observed_seconds) / (900 + work_seconds)
            eta = rate * sum(weight for case, weight in forecast_weights.items() if case not in finished_ids)
        save_json(output / 'progress.json', dict(
            status=status, jobs_completed=completed, jobs_total=size, cases_completed=completed_cases,
            cases_total=len(cases), current_job=current_job, updated_epoch=time.time(), elapsed_seconds=elapsed,
            estimated_remaining_seconds=eta, deadline_epoch=args.deadline_epoch, detail=detail,
            eta_basis='prompt-weighted preflight' if weighted_eta else 'completed jobs',
        ))
        last_write = now

    progress('loading_model', force=True)
    model = NextTokenModel(args.model_dir, device, dtype_name, spec=spec)
    if reference is not None and model.vocab != reference.device['vocabulary']:
        raise ValueError('The vocabulary width differs from the completed top-k study')
    # Check every answer suffix before starting the first decomposition.
    prompts = {}
    for example, _ in cases:
        formatted = format_example(example)
        try:
            ids = model.tokenizer(formatted.text, add_special_tokens=False).input_ids
            answers = choice_token_ids(model.tokenizer, formatted)
        except ValueError as error:
            raise ValueError(f'{spec.hub_id} cannot score {example.stable_id}: {error}') from error
        prompts[example.stable_id] = (formatted, ids, answers)
    interventions = ExperimentInterventions(model, args.data_dir) if reference is None else None
    save_json(output / 'device.json', dict(device=model.device, dtype=str(model.dtype), vocabulary=model.vocab,
                                           model=model_info['model'], bos_token_id=model.bos_token_id))
    print(f'Starting {len(cases)} prompts, {size} jobs, model={spec.hub_id}, device={model.device}', flush=True)

    try:
        for example, jobs in cases:
            guard()
            case_dir = output / 'cases' / example.stable_id
            if (case_dir / 'complete.json').exists():
                continue
            case_start, case_counts = time.monotonic(), model.counters()
            formatted, ids, answers = prompts[example.stable_id]
            reference_native = None
            if reference is not None:
                archived_case = reference.case_data(example.stable_id)
                reference_native = archived_case['model']
                if list(ids) != archived_case['input_ids'] or list(answers) != reference_native['choice_ids']:
                    raise ValueError(f'Tokenization differs from the top-k study for {example.stable_id}')
            oracle = PromptOracle(model, ids, answers, example.correct,
                                  targets={job['target'] for job in jobs},
                                  full_cache_mib=FULL_VECTOR_CACHE_MIB if reference is not None else 256,
                                  frozen_top_ids=reference_native['top_ids'] if reference_native is not None else None)
            oracle.native['unrestricted_label_text_correct'] = (
                oracle.native['top1_text'].strip() == formatted.correct_label
            )
            if reference_native is not None:
                oracle.native['reference_constrained_correct'] = reference_native['constrained_correct']
                oracle.native['reference_top128_max_probability_delta'] = float(np.max(np.abs(
                    np.asarray(oracle.native['reference_top_probs']) - reference_native['top_probs']
                )))
            save_json(case_dir / 'native.json', dict(source=asdict(example), formatted=asdict(formatted),
                      input_ids=ids, model=oracle.native))
            prepared, banks, partitions, calibrations, equivalent_jobs = {}, {}, {}, {}, {}
            probes = {(job['profile'], job['law']): job['id'] for job in jobs
                      if job['grouping'] == 'position' and job['target'] == 'top32_other'
                      and job['epsilon'] == .05 and job['cutoff'] and not job['exhaustive']}
            for job in jobs:
                guard()
                job_id = job['id']
                destination = case_dir / 'jobs' / (job_id + '.json')
                if destination.exists():
                    continue
                current_job = dict(case=example.stable_id, task=example.task, **job)
                progress(force=True)
                profile_key = job['profile']
                bank_key = (profile_key, job['law'])
                partition_key = (*bank_key, job['grouping'])
                profile = config['profiles'][profile_key]
                if reference is None and profile_key not in prepared:
                    prepared[profile_key] = interventions.prepare(
                        formatted, profile, seed_for(config['seed'], example.stable_id, profile_key),
                    )
                if reference is None and not prepared[profile_key].active:
                    save_json(destination, dict(job=job, status='no_editable_scope', group_count=0))
                    completed += 1
                    continue
                if bank_key not in banks:
                    bank_name = '-'.join(bank_key)
                    bank_file = case_dir / 'banks' / (bank_name + '.npz')
                    bank_audit = case_dir / 'banks' / (bank_name + '.json')
                    if bank_audit.exists():
                        with np.load(bank_file, allow_pickle=False) as archive:
                            banks[bank_key] = (dict(archive), read_json(bank_audit))
                    elif reference is not None:
                        rows, metadata = reference.bank(example.stable_id, *bank_key)
                        banks[bank_key] = rows, metadata
                        save_arrays(bank_file, **rows)
                        save_json(bank_audit, metadata)
                    else:
                        banks[bank_key] = interventions.bank(
                            prepared[profile_key], job['law'], profile,
                            seed_for(config['seed'], example.stable_id, profile_key),
                        )
                        rows, metadata = banks[bank_key]
                        save_arrays(bank_file, **rows)
                        save_json(bank_audit, metadata)
                rows, _ = banks[bank_key]
                if partition_key not in partitions:
                    before = oracle.counters()
                    start = time.monotonic()
                    if reference is not None:
                        groups, audit = reference.partition(example.stable_id, *partition_key)
                        audit = dict(reused=True, reference_audit=audit)
                    elif job['grouping'] == 'adaptive_rebuild':
                        probe = read_json(case_dir / 'jobs' / (probes[bank_key] + '.json'))
                        groups, audit = adaptive_partition(probe)
                    else:
                        groups, audit = interventions.groups(
                            prepared[profile_key], rows['calibration'], job['grouping'],
                            lambda sequences: oracle.evaluate('choice_probability', sequences),
                            seed_for(config['seed'], example.stable_id, *partition_key),
                            guard, config['batch_size'], calibrations.get(bank_key),
                        )
                        if audit['calibration'] is not None:
                            calibrations[bank_key] = audit['calibration']
                    groups = tuple(sorted(tuple(sorted(map(int, group))) for group in groups))
                    partitions[partition_key] = (groups, audit | {
                        'calibration_cost': differences(before, oracle.counters()),
                        'partition_seconds': time.monotonic()-start,
                    })
                    save_json(case_dir / 'partitions' / ('-'.join(partition_key) + '.json'),
                              dict(groups=groups, audit=partitions[partition_key][1]))
                groups, audit = partitions[partition_key]
                if not groups:
                    save_json(destination, dict(job=job, status='no_editable_groups', group_count=0, grouping=audit))
                    completed += 1
                    continue
                signature = (*bank_key, groups, job['target'], job['epsilon'], job['cutoff'], job['exhaustive'])
                if signature in equivalent_jobs:
                    original_id = equivalent_jobs[signature]
                    result = read_json(case_dir / 'jobs' / (original_id + '.json'))
                    result.update(job=job, equivalent_to=original_id, grouping=audit)
                    save_json(destination, result)
                    completed += 1
                    continue
                equivalent_jobs[signature] = job_id
                active = {index for group in groups for index in group}
                fixed = [i for i in range(len(ids)) if i not in active]
                anchors, holdout = (np.array(rows[name], copy=True) for name in ('anchors', 'holdout'))
                anchors[:, fixed] = np.asarray(ids)[fixed]
                holdout[:, fixed] = np.asarray(ids)[fixed]
                if not np.array_equal(anchors[0], ids):
                    raise ValueError('The first empirical anchor must be the original prompt')
                focus, decisions, gold = output_indices(job['target'], oracle)
                before = oracle.counters()
                result = run_search(
                    anchors, groups, lambda batch: oracle.evaluate(job['target'], batch),
                    holdout=holdout, epsilon=job['epsilon'], reference_cutoff=job['cutoff'],
                    batch_size=config['batch_size'], max_nodes=None,
                    max_component_bytes=(FULL_COMPONENT_RAM_MIB if reference is not None else
                                         config.get('workspace_mib', 1024)) * 2**20,
                    guard=guard,
                    point_cache_bytes=(224 if job['target'] == 'full_probability' else 64) * 2**20,
                    spill_directory=(args.scratch_dir or tempfile.gettempdir()) if reference is not None else None,
                    focus_indices=focus, decision_indices=decisions, return_arrays=True, collect_details=True,
                    projection_indices=oracle.top_ids[:32] if job['target'] == 'full_probability' else None,
                    exhaustive=job['exhaustive'],
                    on_step=lambda event: progress(detail=event),
                )
                result['cost'] = differences(before, oracle.counters())
                arrays = {name: result.pop(name) for name in ARRAYS if name in result}
                scores = {}
                kwargs = dict(kind=TARGETS[job['target']], decision_indices=decisions, gold_index=gold)
                for split in ('anchor', 'holdout'):
                    key = split + '_truth'
                    if key in arrays:
                        scores[split] = score_reconstruction(arrays[key], arrays[split+'_prediction'], **kwargs)
                if 'anchor_truth' in arrays:
                    scores['native'] = score_reconstruction(arrays['anchor_truth'][:1],
                                                            arrays['anchor_prediction'][:1], **kwargs)
                if reference is not None and arrays:
                    result['projected_scores'] = paired_output_scores(arrays, oracle.top_ids)
                    result['archived_projection'] = 'top128_other'
                    # Preserve paired output rows without writing a full-vocabulary NPZ for every fit.
                    arrays = {key: _project(value, oracle.top_ids) for key, value in arrays.items()}
                result.update(job=job, scores=scores, groups=groups, group_count=len(groups), grouping=audit,
                              bank_geometry=bank_geometry(anchors, holdout, groups),
                              distinct_anchor_rows=len({row.tobytes() for row in anchors}),
                              distinct_holdout_rows=len({row.tobytes() for row in holdout}),
                              native_choice_correct=oracle.native['constrained_correct'])
                if result['status'] == 'deadline' or (result.get('holdout') or {}).get('status') == 'deadline':
                    if arrays:
                        save_arrays(case_dir / 'partial' / (job_id + '.npz'), **arrays)
                    save_json(case_dir / 'partial' / (job_id + '.json'), result)
                    raise TimeoutError('Search reached the global run deadline')
                if arrays:
                    save_arrays(case_dir / ('projections' if reference is not None else 'arrays') /
                                (job_id + '.npz'), **arrays)
                save_json(destination, result)
                completed += 1
                progress()
            statistics = [condition_summary(read_json(case_dir / 'jobs' / (job['id'] + '.json'))) for job in jobs]
            save_json(case_dir / 'complete.json', dict(
                wall_seconds=time.monotonic()-case_start, cost=differences(case_counts, model.counters()),
                jobs=len(jobs), statuses={value: sum(item['status'] == value for item in statistics)
                                         for value in {item['status'] for item in statistics}},
            ))
            completed_cases += 1
            finished_ids.add(example.stable_id)
            work_seconds += forecast_weights.get(example.stable_id, 0.)
            observed_seconds += time.monotonic() - case_start
            print(f'{completed_cases}/{len(cases)} {example.task}: {completed}/{size} jobs, '
                  f'{time.monotonic()-case_start:.1f} seconds', flush=True)
            progress(force=True)
    except TimeoutError:
        progress('deadline', force=True)
        return 2
    current_job = None
    progress('complete', force=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'data-dir', 'model-dir', 'results-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--model', choices=MODEL_NAMES)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--dtype', choices=('auto', 'float16', 'bfloat16', 'float32'))
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--reference-run', type=Path)
    parser.add_argument('--reference-limit', type=int)
    parser.add_argument('--scratch-dir', type=Path)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.reference_limit is not None and (args.reference_run is None or args.reference_limit < 1):
        parser.error('--reference-limit needs a reference run and a positive prompt count')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
