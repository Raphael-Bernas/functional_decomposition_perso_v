"""Count planned hybrid rows and estimate model time without loading weights."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import spacy
from transformers import AutoConfig, AutoTokenizer

from adapter import CALIBRATED, wordnet_path
from assets import checkpoint_info
from dataset import choice_token_ids, format_example, load_examples
from interventions import DonorSampler, WordNet, corpus_frequencies
from run import conditions, seed_for


RESTRICTED = {'frequency_fixed', 'frequency_only', 'syntax_fixed', 'function_only'}
ORDERS = {'first_order': 1, 'second_order': 2, 'exhaustive': None}


def hybrid_keys(anchors, recipients, active, cap=None):
    """Enumerate choices only for coordinates where their two observed IDs differ."""
    keys = set()
    for donor in anchors:
        for recipient in recipients:
            changed = np.flatnonzero(recipient != donor).tolist()
            changed = [col for col in changed if col in active]
            limit = len(changed) if cap is None else min(cap, len(changed))
            for order in range(limit+1):
                for coalition in combinations(changed, order):
                    row = donor.copy()
                    columns = list(coalition)
                    row[columns] = recipient[columns]
                    keys.add(row.tobytes())
    return keys


def per_case(example, jobs, config, sampler, nlp):
    formatted = format_example(example)
    prepared_profiles, prepared_sizes = {}, {}
    for job in jobs:
        profile = config['profiles'][job['profile']]
        width = profile['max_positions']
        if width not in prepared_sizes:
            prepared_sizes[width] = sampler.prepare(
                formatted.text, editable_span=formatted.mutable_span, max_positions=width, nlp=nlp,
            )
        prepared_profiles[job['profile']] = prepared_sizes[width]

    positions = sorted({i for prepared in prepared_profiles.values() for i in prepared.active})
    remap = {position: index for index, position in enumerate(positions)}
    native = next(iter(prepared_profiles.values())).ids
    original = native[positions].astype(np.int32)
    compact = {key: {original.tobytes()} for key in ORDERS}
    full = {key: set() for key in ORDERS}
    geometries, full_requests = [], 0
    by_bank = defaultdict(list)
    for job in jobs:
        by_bank[(job['profile'], job['law'])].append(job)

    for (profile, law), bank_jobs in by_bank.items():
        prepared = prepared_profiles[profile]
        if not prepared.active:
            continue
        settings = config['profiles'][profile]
        bank, audit = sampler.banks(
            prepared, law, seed=seed_for(config['seed'], example.stable_id, profile),
            anchors=settings['anchors'], holdout=settings['holdout'], calibration=settings['calibration'],
            fraction=settings['fraction'],
        )
        anchors, holdout, calibration = (bank[phase][:, positions].astype(np.int32)
                                         for phase in ('anchors', 'holdout', 'calibration'))
        recipients = np.vstack((anchors, holdout))
        active = {remap[pos] for pos in prepared.active}
        local = {}
        full_jobs = sum(job['target'] == 'full_probability' for job in bank_jobs)
        exact = any(job['exhaustive'] for job in bank_jobs)
        exact_full = any(job['exhaustive'] and job['target'] == 'full_probability' for job in bank_jobs)
        all_points = hybrid_keys(anchors, recipients, active)
        for label, upper in ORDERS.items():
            points = (hybrid_keys(anchors, recipients, active, upper)
                      if upper is not None else all_points)
            points.update(row.tobytes() for row in holdout)
            local[label] = len(points)
            compact[label].update(all_points if exact else points)
            if full_jobs:
                full[label].update(all_points if exact_full else points)
        if any(job['grouping'] in CALIBRATED for job in bank_jobs) and len(active) > 1:
            points = hybrid_keys(calibration, calibration, active, 2)
            local['calibration'] = len(points)
            for keys in compact.values():
                keys.update(points)

        # Restoring a fixed token to native can create new hybrids outside the
        # full-position bank if both donor and recipient changed that position.
        fixed_sets = set()
        for method in set(job['grouping'] for job in bank_jobs) & RESTRICTED:
            partition = sampler.partition(prepared, method)
            if not partition:
                continue
            fixed = tuple(sorted(active - {remap[p] for group in partition for p in group}))
            if not fixed or fixed in fixed_sets:
                continue
            fixed_sets.add(fixed)
            columns = list(fixed)
            donor, recipient = anchors.copy(), recipients.copy()
            donor[:, columns] = original[columns]
            recipient[:, columns] = original[columns]
            for label, upper in ORDERS.items():
                compact[label].update(hybrid_keys(donor, recipient, active - set(fixed), upper))
                compact[label].update(row.tobytes() for row in recipient)

        full_requests += full_jobs
        geometries.append(dict(profile=profile, law=law, positions=len(active),
                               edits_per_row=audit['max_edits_per_row'], **local))

    return dict(case=example.stable_id, task=example.task, tokens=len(native), jobs=len(jobs),
                bank_geometries=geometries,
                compact_rows={key: len(rows) for key, rows in compact.items()},
                full_rows={key: len(rows) for key, rows in full.items()}, full_jobs=full_requests)


def forecast(cases, reference_tokens, seconds_per_row):
    output = dict(rows={}, model_hours={}, tasks={})
    for key in ORDERS:
        hours = 0.0
        counts = Counter()
        for case in cases:
            compact, full = case['compact_rows'][key], case['full_rows'][key]
            counts.update(compact_cache=compact, full_cache=full)
            if seconds_per_row is None:
                continue
            effective_row_seconds = seconds_per_row * (.2 + .8 * case['tokens'] / reference_tokens)
            seconds = (compact + full) * effective_row_seconds
            case.setdefault('estimated_model_seconds', {})[key] = seconds
            hours += seconds / 3600
            task = output['tasks'].setdefault(case['task'], {})
            task[key] = task.get(key, 0.) + seconds / 3600
        output['rows'][key] = dict(counts)
        if seconds_per_row is not None:
            output['model_hours'][key] = hours
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'data-dir', 'model-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--per-task', type=int, help='Use a nested subset for a faster forecast')
    parser.add_argument('--reference-tokens', type=float, default=66)
    parser.add_argument('--seconds-per-row', type=float, help='Measured model seconds per input at reference length')
    args = parser.parse_args()
    if args.output is not None and args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error('Write the forecast outside the code directory')
    config = json.loads(args.config.read_text())
    sample_count = config['per_task'] if args.per_task is None else args.per_task
    if not 1 <= sample_count <= config['per_task']:
        parser.error('--per-task must be within the configured sample size')
    if args.reference_tokens <= 0 or (args.seconds_per_row is not None and args.seconds_per_row <= 0):
        parser.error('Timing inputs must be positive')
    spec, model_info = checkpoint_info(args.model_dir, verify_weights=False)
    checkpoint = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if checkpoint.model_type != spec.model_type:
        parser.error('Checkpoint architecture disagrees with its revision manifest')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        parser.error('This study requires a fast tokenizer for token offsets')
    nlp = spacy.load('en_core_web_sm')
    vocab = checkpoint.get_text_config().vocab_size
    frequency = corpus_frequencies(tokenizer, args.data_dir / 'wikitext_train.parquet', vocab_size=vocab)
    sampler = DonorSampler(tokenizer, frequency, context_alternatives=WordNet(wordnet_path()))
    started = time.monotonic()
    task_count = Counter()
    cases = []
    for case in load_examples(args.data_dir, sample_count, config['seed']):
        choice_token_ids(tokenizer, format_example(case))
        jobs = conditions(config, task_count[case.task])
        task_count[case.task] += 1
        record = per_case(case, jobs, config, sampler, nlp)
        if spec.slug != 'qwen':
            record['tokens'] += 1
        cases.append(record)
        if len(cases) % 8 == 0:
            print(f'Inspected {len(cases)} prompts in {time.monotonic()-started:.1f} seconds', file=sys.stderr)
    document = dict(
        prompts=len(cases), jobs=sum(case['jobs'] for case in cases), prompts_by_task=dict(task_count),
        model=model_info,
        estimates=forecast(cases, args.reference_tokens, args.seconds_per_row),
        timing=dict(reference_tokens=args.reference_tokens, seconds_per_row=args.seconds_per_row,
                    intercept_fraction=.2),
        assumptions=[
            'Unique inputs are charged once per cache kind and prompt. Small-cache evictions and repeated '
            'full-vocabulary runs can increase physical model queries, and full runs also fill the compact cache.',
            'First- and second-order results illustrate sparse positional support. Multi-token groups can mix '
            'several positions in a single term. Exhaustive control jobs are charged in all scenarios.',
            'Exhaustive counts upper-bound the unique legal inputs across partitions, accounting separately for '
            'fixed positions and calibration inputs.',
            'Timing uses a linear sequence-length adjustment, excludes CPU lattice work and output writes, '
            'and depends on batch packing and GPU utilization.',
        ],
        cases=cases,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, indent=2)+'\n')
        document = {key: value for key, value in document.items() if key != 'cases'}
    print(json.dumps(document, indent=2))


if __name__ == '__main__':
    main()
