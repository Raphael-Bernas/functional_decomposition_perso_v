"""Freeze one outcome-blind, passage-matched token-deletion panel for all three models."""
from collections import Counter
import argparse
import fcntl
import hashlib
from itertools import islice
import json
from pathlib import Path

from frontier_store import identity, save
from models import PAPER_MODELS, get_model

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / 'token_decomposition_study_results'
PRIOR = ROOT / 'assets' / 'deletion_study' / 'prior_cases.json'
SEED = 20261214
COUNT = 48
MIN_COUNT = 32
DIMENSION = 8
MAX_LENGTH = 144


def protocol():
    return dict(version=1, seed=SEED, passages=COUNT, minimum_passages=MIN_COUNT, d=DIMENSION, maximum_prompt_length=MAX_LENGTH,
                revisions={name: get_model(name).revision for name in PAPER_MODELS},
                exclusions_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest())


def prior_exclusions():
    previous = json.loads(PRIOR.read_bytes()).values()
    return {col: {value for run in previous for value in run[col]}
            for col in ('passages', 'spans', 'multirc_docs')}


def case_keys(case):
    a, b = case['mutable_span']
    span = ' '.join(case['text'][a:b].casefold().split())
    keys = {'passages': case['passage_id'], 'spans': hashlib.sha256(span.encode()).hexdigest()}
    if case['task'] == 'multirc':
        keys['multirc_docs'] = case['source_id'].split(':')[0]
    return keys


def eligible_cases(candidates, tokenizers):
    from scaling_data import _positions
    candidates = iter(candidates)
    while block := list(islice(candidates, 256)):
        rows = [dict(c, geometry={}) for c in block]
        for name, tokenizer in tokenizers.items():
            if not rows:
                break
            enc = tokenizer([c['text'] for c in rows], add_special_tokens=False,
                            return_offsets_mapping=True, verbose=False)
            keep = []
            for c, offsets in zip(rows, enc['offset_mapping'], strict=True):
                ix = _positions(offsets, c['mutable_span'])
                if len(ix) == DIMENSION and len(offsets) <= MAX_LENGTH:
                    c['geometry'][name] = dict(d=len(ix), L=len(offsets), positions=list(ix))
                    keep.append(c)
            rows = keep
        yield from rows


def select(candidates, count, excluded, minimum=None):
    minimum = count if minimum is None else minimum
    used = {k: set(v) for k, v in excluded.items()}
    ranked = sorted(candidates, key=lambda c: identity([SEED, c['id']]))
    tasks = Counter()
    selected = []
    while len(selected) < count:
        available = (c for c in ranked if all(v not in used[k] for k, v in case_keys(c).items()))
        case = min(available, key=lambda c: tasks[c['task']], default=None)
        if case is None:
            if len(selected) >= minimum:
                break
            raise ValueError(f'Only {len(selected)} distinct passages met the frozen criteria for {count}.')
        for k, v in case_keys(case).items():
            used[k].add(v)
        tasks[case['task']] += 1
        selected.append(dict(case, split='evaluation', d=DIMENSION, target_d=DIMENSION, gold=case['correct']))
    return selected


def tokenizers(work):
    from assets import CHECKPOINT_METADATA, checkpoint_info, checkpoint_path
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    out = {}
    for name in PAPER_MODELS:
        spec = get_model(name)
        try:
            path = checkpoint_path(work, name)
        except FileNotFoundError:
            path = snapshot_download(spec.hub_id, revision=spec.revision,
                                     allow_patterns=list(CHECKPOINT_METADATA))
        else:
            checkpoint_info(path, name, verify_weights=False)
        out[name] = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    return out


def valid_labels(cases, readers):
    from dataset import choice_token_ids
    from scaling_data import formatted_case
    for case in cases:
        try:
            for name, tokenizer in readers.items():
                labels = choice_token_ids(tokenizer, formatted_case(case))
                case['geometry'][name]['choice_ids'] = list(labels)
        except ValueError:
            continue
        yield case


def frozen_panel(work):
    from assets import fetch_file
    from dataset import fetch_datasets
    from frontier_games import _candidates
    from scaling_data import SOURCES
    work = Path(work).resolve()
    if work.is_relative_to(ROOT):
        raise ValueError('Choose a results directory outside the source checkout.')
    folder = work / 'runs/deletion-tradeoff-v1/design'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'panel.json'
    with (folder / '.panel.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            panel = json.loads(path.read_bytes())
            saved_digest = panel.pop('sha256')
            if panel['protocol'] != protocol() or identity(panel) != saved_digest:
                raise ValueError('Existing panel differs from the frozen design or failed its integrity check.')
            return panel | {'sha256': saved_digest}
        data = work / 'data'
        fetch_datasets(data)
        name = 'eraser_multirc.tar.gz'
        url, digest = SOURCES[name]
        fetch_file(url, data / name, digest)
        readers = tokenizers(work)
        eligible = list(valid_labels(eligible_cases(_candidates(work, SEED), readers), readers))
        cases = select(eligible, COUNT, prior_exclusions(), minimum=MIN_COUNT)
        panel = dict(protocol=protocol(), cases=cases, eligible_by_task=dict(Counter(c['task'] for c in eligible)),
                     selected_by_task=dict(Counter(c['task'] for c in cases)))
        panel['sha256'] = identity(panel)
        save(path, panel)
        return panel


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    args = parser.parse_args()
    panel = frozen_panel(args.work_dir)
    print(f"{len(panel['cases'])} passages at d={DIMENSION} for every model. Panel {panel['sha256']}")
    print(panel['selected_by_task'])
