"""Freeze the completed Qwen passages whose token deletions agree on all three models."""
from collections import Counter
import fcntl
import json
from pathlib import Path

from dataset import choice_token_ids
from deletion_panel import MAX_LENGTH, tokenizers
from deletion_study import remember
from frontier_store import identity, save
from models import PAPER_MODELS, get_model
from scaling_data import _positions, formatted_case


def read(path):
    return json.loads(path.read_bytes())


def completed_source(source):
    queue = read(source/'queue.json')
    protocol = read(source/'protocol.json')
    progress = read(source/'progress.json')
    clock = read(source/'clock.json')
    complete = clock['status'] == 'complete' and progress['stage'] == 'complete'
    deadline = clock['status'] == 'time_limit' and clock.get('active') is False
    if (not (complete or deadline)
            or protocol['model'] != get_model('qwen2b').manifest() or protocol['seeds'] != [0, 1]
            or identity(queue['cases']) != queue['sha256'] or protocol['queue_sha256'] != queue['sha256']):
        raise ValueError('Expected the completed pinned Qwen extension and its original frozen queue.')
    ids = {receipt.parent.name for receipt in (source/'cases').glob('*/done.json')}
    cases = [row for row in queue['cases'] if row['id'] in ids]
    if (not cases or len(cases) != len(ids) or len({c['id'] for c in cases}) != len(ids)
            or (complete and len(cases) != progress['completed'])):
        raise ValueError('Qwen completed-count, passage receipts and frozen queue disagree.')
    for row in cases:
        receipt = read(source/'cases'/row['id']/'done.json')
        if (receipt['case'], receipt['d'], receipt['seeds']) != (row['id'], row['d'], [0, 1]):
            raise ValueError(f'Invalid Qwen receipt for {row["id"]}.')
    return cases, dict(queue_sha256=queue['sha256'], protocol_sha256=identity(protocol),
                       completed_ids_sha256=identity([c['id'] for c in cases]), completed=len(cases))


def geometry(case, tokenizer):
    text, span = case['text'], case['mutable_span']
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets, ids = encoded['offset_mapping'], encoded['input_ids']
    pos = _positions(offsets, span)
    if len(pos) != case['d']:
        return None, 'different_token_count'
    if len(ids) > MAX_LENGTH:
        return None, 'prompt_length'
    if text[offsets[pos[0]][0]:span[0]].strip() or text[span[1]:offsets[pos[-1]][1]].strip():
        return None, 'token_crosses_text_boundary'
    try:
        choices = choice_token_ids(tokenizer, formatted_case(case))
    except ValueError:
        return None, 'answer_label_encoding'
    # Compare what the LM actually receives after deletion. Equal d and matching span endpoints
    # alone allow different internal splits, whitespace and duplicate physical queries.
    bits = {p: 1 << j for j, p in enumerate(pos)}
    rows = [tuple(t for i, t in enumerate(ids) if i not in bits or mask & bits[i])
            for mask in range(1 << len(pos))]
    unique = dict.fromkeys(rows)
    decode = tokenizer.batch_decode(list(unique), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    strings = dict(zip(unique, decode, strict=True))
    keys = {row: i for i, row in enumerate(unique)}
    return dict(positions=list(pos), L=len(ids), choice_ids=list(choices),
                native_span_tokens=len(_positions(offsets, case['original_span'])),
                deletion_text_sha256=identity([strings[r] for r in rows]),
                physical_partition_sha256=identity([keys[r] for r in rows])), None


def build_panel(cases, readers):
    selected, excluded = [], []
    for case in cases:
        geometries, reasons = {}, {}
        for model in PAPER_MODELS:
            info, reason = geometry(case, readers[model])
            if reason:
                reasons[model] = reason
                continue
            geometries[model] = info
            if model == 'qwen2b':
                if any(info[k] != case[k] for k in ('positions', 'L', 'choice_ids', 'native_span_tokens')):
                    raise ValueError(f'Qwen tokenizer disagrees with saved geometry for {case["id"]}.')
            elif qwen := geometries.get('qwen2b'):
                if info['deletion_text_sha256'] != qwen['deletion_text_sha256']:
                    reasons[model] = 'different_deleted_text'
                elif info['physical_partition_sha256'] != qwen['physical_partition_sha256']:
                    reasons[model] = 'different_duplicate_input_partition'
        if reasons:
            excluded.append(dict(case=case['id'], d=case['d'], span_kind=case['span_kind'], reasons=reasons))
        else:
            selected.append(dict(case, geometry=geometries))
    return selected, excluded


def frozen_matched_queue(work, out, model_key):
    if model_key not in ('llama', 'gemma-base'):
        raise ValueError('Expected the pinned Llama or base Gemma model.')
    base = Path(work)/'runs'
    source = base/'deletion-extended-v1/qwen2b'
    folder = base/'deletion-matched-v1/design'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'panel.json'
    with (folder/'.panel.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        candidates, reference = completed_source(source)
        versions = {k:get_model(k).revision for k in PAPER_MODELS}
        if path.is_file():
            panel = read(path)
            signature = panel.pop('sha256')
            if (identity(panel) != signature or panel['source'] != reference or panel['tokenizers'] != versions
                    or panel['schema'] != 1):
                raise ValueError('Frozen matched panel differs from the original Qwen reference or pins.')
        else:
            cases, excluded = build_panel(candidates, tokenizers(work))
            panel = dict(schema=1, source=reference, tokenizers=versions, cases=cases, excluded=excluded)
            signature = identity(panel)
            save(path, dict(panel, sha256=signature))
        if not panel['cases']:
            raise ValueError(f'No passage shared the complete deletion game on all three tokenizers. See {path}.')
    cases = [{**{k:v for k,v in c.items() if k != 'geometry'}, **c['geometry'][model_key]}
             for c in panel['cases']]
    manifest = dict(version=1, cases=cases, sha256=identity(cases), panel_sha256=signature,
                    tokenizer_revision=versions[model_key], reference_sha256=reference['queue_sha256'],
                    reference_completed=reference['completed'], exclusions=len(panel['excluded']),
                    composition=dict(Counter(f"{c['d']}/{c['span_kind']}" for c in cases)))
    remember(Path(out)/'queue.json', manifest)
    return manifest
