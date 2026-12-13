"""Outcome-blind Qwen passage queue for the duration-scaled token deletion study."""
from collections import Counter, defaultdict, deque
from itertools import islice
import json

from assets import fetch_file
from dataset import choice_token_ids, fetch_datasets
from deletion_panel import MAX_LENGTH, case_keys, prior_exclusions
from frontier_games import _candidates
from frontier_store import identity, save
from scaling_data import SOURCES, _positions, formatted_case

DIMENSIONS = (8, 9, 10)
SEED = 20261215
MAX_CASES = 3000


def subspan(case, offsets):
    """Use a whole editable span when possible; separately label exact-token windows."""
    left, right = case['mutable_span']
    native = _positions(offsets, (left, right))
    n = len(native)
    if n < DIMENSIONS[0] or len(offsets) > MAX_LENGTH:
        return None
    d = n
    positions = native
    kind = 'whole_span'
    if n > DIMENSIONS[-1]:
        d = DIMENSIONS[int(identity([SEED, case['id'], 'd'])[:12], 16) % len(DIMENSIONS)]
        choices = []
        text = case['text']
        for j in range(n - d + 1):
            lo = max(left, offsets[native[j]][0])
            hi = min(right, offsets[native[j+d-1]][1])
            # Avoid cutting words or an overlapping integer tokenizer offset.
            inside_word = (lo > left and text[lo-1].isalnum() and text[lo].isalnum()
                           or hi < right and text[hi-1].isalnum() and text[hi].isalnum())
            picked = native[j:j+d]
            if not inside_word and lo < hi and _positions(offsets, (lo, hi)) == picked:
                choices.append((lo, hi, picked))
        if not choices:
            return None
        index = int(identity([SEED, case['id'], 'start'])[:12], 16) % len(choices)
        left, right, positions = choices[index]
        kind = 'window_in_context'
    return dict(case, original_span=list(case['mutable_span']), mutable_span=[left, right], d=d,
                native_span_tokens=n, L=len(offsets), positions=list(positions), span_kind=kind,
                gold=case['correct'])


def ranked_queue(items, excluded, limit):
    """Balance dimension and task within a fixed, outcome-independent order."""
    groups = defaultdict(lambda: defaultdict(deque))
    for case in sorted(items, key=lambda x: identity([SEED, x['id']])):
        groups[case['d'], case['span_kind']][case['task']].append(case)
    used = {key: set(vals) for key, vals in excluded.items()}
    tasks = Counter()
    queue = []
    while len(queue) < limit:
        before = len(queue)
        for d in DIMENSIONS:
            if len(queue) >= limit:
                break
            for kind in ('whole_span', 'window_in_context'):
                pools = groups[d, kind]
                chosen = None
                for task in sorted(pools, key=lambda t: (tasks[d, kind, t], t)):
                    while pools[task]:
                        item = pools[task].popleft()
                        keys = case_keys(item)
                        if all(v not in used[k] for k, v in keys.items()):
                            chosen = item
                            for k, v in keys.items():
                                used[k].add(v)
                            break
                    if chosen is not None:
                        tasks[d, kind, task] += 1
                        queue.append(chosen)
                        break
                if chosen is not None:
                    break
        if before == len(queue):
            break
    return queue


def frozen_queue(work, out, tokenizer):
    path = out/'queue.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if identity(manifest['cases']) != manifest['sha256']:
            raise ValueError('Saved extension queue failed its checksum.')
        return manifest
    prior_panel = work/'runs/deletion-tradeoff-v1/design/panel.json'
    if not prior_panel.exists():
        prior_panel = work/'runs/deletion-tradeoff-v1/qwen2b/manifest.json'
    excluded = prior_exclusions()
    old = json.loads(prior_panel.read_text()) if prior_panel.exists() else {}
    if old and identity({k:v for k,v in old.items() if k != 'sha256'}) != old.get('sha256'):
        raise ValueError('Previous passage panel failed its integrity check.')
    for case in old.get('cases', []):
        for k, v in case_keys(case).items():
            excluded[k].add(v)
    data = work/'data'
    fetch_datasets(data)
    name = 'eraser_multirc.tar.gz'
    fetch_file(SOURCES[name][0], data/name, SOURCES[name][1])
    items = []
    it = iter(_candidates(work, SEED))
    while block := list(islice(it, 192)):
        enc = tokenizer([c['text'] for c in block], return_offsets_mapping=True, add_special_tokens=False, verbose=False)
        for case, offsets in zip(block, enc['offset_mapping'], strict=True):
            if any(v in excluded[k] for k,v in case_keys(case).items()):
                continue
            row = subspan(case, offsets)
            if row:
                items.append(row)
    cases = ranked_queue(items, excluded, MAX_CASES)
    valid = []
    for row in cases:
        try:
            row['choice_ids'] = list(choice_token_ids(tokenizer, formatted_case(row)))
        except ValueError:
            continue
        valid.append(row)
    cases = valid
    if {r['d'] for r in cases} != set(DIMENSIONS):
        raise ValueError('Insufficient eligible passages for the three prespecified token lengths.')
    manifest = dict(version=1, seed=SEED, sha256=identity(cases), prior_panel_sha256=old.get('sha256'),
                    composition=dict(Counter(f"{r['d']}/{r['span_kind']}" for r in cases)), cases=cases)
    save(path, manifest)
    return manifest


def _llama_matches(reference, tokenizer):
    """Retokenize the same text span, keeping only matches at the same editable dimension."""
    eligible = {d: deque() for d in DIMENSIONS}
    skipped = Counter()
    for start in range(0, len(reference['cases']), 192):
        block = reference['cases'][start:start + 192]
        enc = tokenizer([c['text'] for c in block], return_offsets_mapping=True,
                        add_special_tokens=False, verbose=False)
        for i, (case, offsets) in enumerate(zip(block, enc['offset_mapping'], strict=True)):
            span = case['mutable_span']
            positions = _positions(offsets, span)
            if len(positions) != case['d']:
                skipped['different_token_count'] += 1
                continue
            if len(offsets) > MAX_LENGTH:
                skipped['prompt_length'] += 1
                continue
            left, right = span
            text = case['text']
            if (text[offsets[positions[0]][0]:left].strip()
                    or text[right:offsets[positions[-1]][1]].strip()):
                skipped['token_crosses_text_boundary'] += 1
                continue
            try:
                labels = choice_token_ids(tokenizer, formatted_case(case))
            except ValueError:
                skipped['answer_label_encoding'] += 1
                continue
            eligible[case['d']].append(dict(case, positions=list(positions), L=len(offsets),
                native_span_tokens=len(_positions(offsets, case['original_span'])), choice_ids=list(labels),
                qwen_queue_index=start+i))
    if not all(eligible.values()):
        raise ValueError('The Llama tokenizer yielded an empty length stratum on the shared passages.')
    cases = []
    while any(eligible.values()):
        for d in DIMENSIONS:
            if eligible[d]:
                cases.append(eligible[d].popleft())
    return cases, dict(skipped)


def frozen_llama_queue(work, out, tokenizer):
    from models import get_model
    path = out/'queue.json'
    if path.exists():
        manifest = json.loads(path.read_bytes())
        if (identity(manifest['cases']) != manifest['sha256']
                or manifest.get('tokenizer_revision') != get_model('llama').revision):
            raise ValueError('Existing Llama passage queue differs from its manifest.')
        return manifest

    qwen_folder = work/'runs/deletion-extended-v1/qwen2b'
    if (qwen_folder/'queue.json').is_file():
        reference = json.loads((qwen_folder/'queue.json').read_bytes())
        if identity(reference['cases']) != reference['sha256']:
            raise ValueError('Qwen reference queue failed its checksum.')
    else:
        # Llama can launch before Qwen: prepare the same reference using only its tokenizer.
        from assets import CHECKPOINT_METADATA, checkpoint_path
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        try:
            tokenizer_path = checkpoint_path(work, 'qwen2b')
        except FileNotFoundError:
            spec = get_model('qwen2b')
            tokenizer_path = snapshot_download(spec.hub_id, revision=spec.revision,
                                               allow_patterns=list(CHECKPOINT_METADATA))
        qwen = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, use_fast=True)
        reference = frozen_queue(work, out/'qwen-reference', qwen)
    cases, skipped = _llama_matches(reference, tokenizer)
    manifest = dict(version=1, seed=SEED, sha256=identity(cases), cases=cases,
                    tokenizer_revision=get_model('llama').revision, reference_sha256=reference['sha256'],
                    prior_panel_sha256=reference.get('prior_panel_sha256'), reference_count=len(reference['cases']),
                    skipped=skipped, composition=dict(Counter(f"{r['d']}/{r['span_kind']}" for r in cases)))
    save(path, manifest)
    return manifest
