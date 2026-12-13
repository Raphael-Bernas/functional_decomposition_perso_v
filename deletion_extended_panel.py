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
