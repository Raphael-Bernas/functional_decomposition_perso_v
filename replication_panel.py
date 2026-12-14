"""Freeze fresh common natural-text deletion games for the three-model replication."""
from collections import Counter, defaultdict, deque
import fcntl
import json
from itertools import islice
from pathlib import Path

from dataset import DATASETS, Example, _documents, fetch_datasets
from deletion_extended_panel import DIMENSIONS
from deletion_panel import MAX_LENGTH, case_keys, prior_exclusions, tokenizers
from frontier_store import identity, save
from matched_deletion_panel import completed_source, geometry
from models import PAPER_MODELS, get_model
from scaling_data import SOURCES, _positions

SEED = 20261216
TASKS = (*DATASETS, 'multirc')
# Offer several deterministic windows when tokenizer offsets agree but the actual
# edited sequences do not. This is a predeclared candidate-screening rule.
WINDOWS_PER_SOURCE_AND_DIMENSION = 4


def _read(path):
    return json.loads(path.read_bytes())


def historical_cases(work):
    base = work/'runs'
    earlier = base/'deletion-tradeoff-v1/design/panel.json'
    if not earlier.is_file():
        earlier = base/'deletion-tradeoff-v1/qwen2b/manifest.json'
    short = _read(earlier)
    if identity({k:v for k,v in short.items() if k != 'sha256'}) != short['sha256']:
        raise ValueError('The original short-run panel failed its integrity check.')
    extended, stamp = completed_source(base/'deletion-extended-v1/qwen2b')
    return short['cases'] + extended, dict(short_panel=short['sha256'], short_cases=len(short['cases']),
                                           extended=stamp)


def _hellaswag_documents(work):
    """The study stores example IDs. Resolve these to the original video/wikiHow article."""
    spec = DATASETS['hellaswag']
    lookup = {}
    for i, row in enumerate(_documents(work/'data'/spec.filename)):
        stable = Example('hellaswag', spec.split, f"{row['ind']}@{i}", '', (), 0).stable_id
        lookup[stable] = row['source_id']
    return lookup


def _source_keys(case, hellaswag):
    keys = case_keys(case)
    task, source = case['task'], case['source_id']
    if task == 'hellaswag':
        parent = hellaswag[source]
    elif task == 'multirc':
        parent = source.split(':')[0]
    else:
        parent = source
    keys['parent_sources'] = f'{task}/{parent}'
    keys['source_examples'] = f'{task}/{source}'
    return keys


def _history_exclusions(prior, all_sources, hellaswag):
    used = defaultdict(set, prior_exclusions())
    for c in prior:
        for k, v in _source_keys(c, hellaswag).items():
            used[k].add(v)
        if 'original_span' in c:
            used['spans'].add(case_keys(dict(c, mutable_span=c['original_span']))['spans'])
    # Earlier pilot manifests may only contain passage or span hashes. Resolve
    # their parent sources as well before sampling any sibling examples.
    for c in all_sources:
        keys = _source_keys(c, hellaswag)
        if any(v in used[k] for k, v in keys.items() if k in ('passages', 'spans', 'multirc_docs')):
            used['parent_sources'].add(keys['parent_sources'])
    return used


def _visible_offsets(text, offsets):
    """Permit whitespace trimming differences at token edges in the cheap prefilter."""
    result = []
    for lo, hi in offsets:
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi-1].isspace():
            hi -= 1
        result.append((lo, hi))
    return result


def _proposals(case, offsets):
    """Propose windows whose non-whitespace token boundaries agree for all three models."""
    text = case['text']
    a, b = case['mutable_span']
    native = {m:_positions(mapping, (a,b)) for m,mapping in offsets.items()}
    if not all(native.values()):
        return {}
    visible = {m:_visible_offsets(text, mapping) for m,mapping in offsets.items()}
    q = 'qwen2b'
    candidates = {}
    for d in DIMENSIONS:
        qpos = native[q]
        if len(qpos) < d:
            continue
        starts = set()
        for model in PAPER_MODELS:
            idx = native[model]
            pieces = [visible[model][i] for i in idx]
            signatures = {tuple(pieces[j:j+d]) for j in range(len(idx)-d+1)}
            starts = signatures if model == q else starts & signatures
        if not starts:
            continue
        if all(len(idx) == d for idx in native.values()):
            candidates[d,'whole_span'] = [(a,b)]
            continue
        choices = []
        for j in range(len(qpos)-d+1):
            segment = qpos[j:j+d]
            if tuple(visible[q][i] for i in segment) not in starts:
                continue
            lo,hi = max(a,offsets[q][segment[0]][0]), min(b,offsets[q][segment[-1]][1])
            inside = ((lo>a and text[lo-1].isalnum() and text[lo].isalnum()) or
                      (hi<b and text[hi-1].isalnum() and text[hi].isalnum()))
            if lo < hi and not inside and (lo,hi) != (a,b):
                choices.append((lo,hi))
        if choices:
            candidates[d,'window_in_context'] = sorted(set(choices), key=lambda x: identity([SEED,case['id'],x]))[:WINDOWS_PER_SOURCE_AND_DIMENSION]
    return candidates


def _candidate_pools(cases, readers, used, hellaswag, audit):
    pools = defaultdict(deque)
    # Rank original sources first so that a document with more views does not
    # get extra draws in the source-order lottery. Eligibility is assessed per view.
    def source_rank(c):
        group = _source_keys(c,hellaswag)['parent_sources']
        return identity([SEED,group]), identity([SEED,c['id']])
    ranked = sorted(cases, key=source_rank)
    raw = iter(ranked)
    while block := list(islice(raw, 128)):
        fresh = []
        for c in block:
            task = c['task']
            audit[task,'source_rows'] += 1
            if any(v in used[k] for k,v in _source_keys(c,hellaswag).items()):
                audit[task,'excluded_history'] += 1
            else:
                fresh.append(c)
        if not fresh:
            continue
        offsets = {m: readers[m]([c['text'] for c in fresh], add_special_tokens=False,
                                return_offsets_mapping=True,verbose=False)['offset_mapping'] for m in PAPER_MODELS}
        for i, c in enumerate(fresh):
            task = c['task']
            mappings = {m:offsets[m][i] for m in PAPER_MODELS}
            if any(len(x)>MAX_LENGTH for x in mappings.values()):
                audit[task,'excluded_prompt_length'] += 1
                continue
            options = _proposals(c,mappings)
            if not options:
                audit[task,'no_shared_offset_candidate'] += 1
            for (d,kind),spans in options.items():
                pools[d,task,kind].append((c,spans))
                audit[task,f'offset_candidates_d{d}_{kind}'] += 1
    return pools


def _certify(c, readers):
    """Fast single-deletion screen followed by exact verification of all 2**d games."""
    signature = None
    for m in PAPER_MODELS:
        tok = readers[m]
        enc = tok(c['text'],add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        ix = _positions(enc['offset_mapping'], c['mutable_span'])
        if len(ix)!=c['d']:
            return None, f'{m}_dimension'
        ids = enc['input_ids']
        small = [ids]+[ids[:j]+ids[j+1:] for j in ix]
        decoded = tok.batch_decode(small,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if signature is None:
            signature=decoded
        elif decoded != signature:
            return None, f'{m}_single_or_intact_deletion_text'
    geometries = {}
    for m in PAPER_MODELS:
        geom, reason = geometry(c, readers[m])
        if reason:
            return None, f'{m}_{reason}'
        if m != 'qwen2b':
            for key in ('deletion_text_sha256','physical_partition_sha256'):
                if geom[key] != geometries['qwen2b'][key]:
                    return None, f'{m}_{key}'
        geometries[m] = geom
    return geometries, None


def select_cases(cases, prior, readers, hellaswag, count):
    if count < 1:
        raise ValueError('Requested passage count must be positive.')
    used = _history_exclusions(prior, cases, hellaswag)
    audit = Counter()
    pools = _candidate_pools(cases, readers, used, hellaswag, audit)
    original_pool = {key:len(q) for key,q in pools.items()}
    taken = Counter()
    rows = []
    def take(d, task, kind):
        pool = pools[d,task,kind]
        while pool:
            c, spans = pool.popleft()
            if any(v in used[k] for k,v in _source_keys(c,hellaswag).items()):
                audit[task,'previously_selected_source_or_span'] += 1
                continue
            for span in spans:
                item = dict(c, mutable_span=list(span), original_span=c['mutable_span'],
                            source_case_id=c['id'], span_kind=kind, d=d, gold=c['correct'])
                keys = _source_keys(item,hellaswag)
                if any(v in used[k] for k,v in keys.items()):
                    audit[task,'previously_used_window_or_source'] += 1
                    continue
                geom, reason = _certify(item, readers)
                if reason:
                    audit[task,'tested_spans_rejected_'+reason] += 1
                    continue
                for k,v in keys.items():
                    used[k].add(v)
                used['spans'].add(case_keys(c)['spans'])
                item['id'] = f"{task}-replication-{identity([SEED,c['id'],span])[:20]}"
                item.update(geometry=geom, source_group=keys['parent_sources'])
                return item
        return None

    while len(rows) < count:
        before = len(rows)
        for d in DIMENSIONS:
            # Give each dimension one passage per round and, within dimension,
            # rotate the least-represented task and span type that can still contribute.
            tasks = sorted(TASKS, key=lambda t:(sum(taken[d,t,s] for s in ('whole_span','window_in_context')),
                                               identity([SEED,d,t])))
            for t in tasks:
                kinds = sorted(('whole_span','window_in_context'), key=lambda s:taken[d,t,s])
                chosen = None
                for kind in kinds:
                    chosen = take(d,t,kind)
                    if chosen is not None:
                        break
                if chosen is not None:
                    rows.append(chosen)
                    taken[d,t,kind] += 1
                    if len(rows)%100==0:
                        print(f'Frozen {len(rows)}/{count} tokenizer-certified replication passages',flush=True)
                    break
            if len(rows)==count:
                break
        if len(rows)==before:
            break
    def flat(counter):
        return {'/'.join(map(str,k)):v for k,v in sorted(counter.items())}
    return rows, dict(composition=flat(taken),screening_counts=flat(audit),
                      candidate_source_views_per_stratum=flat(original_pool))


def freeze_replication_panel(work, folder, count):
    """Lock and freeze the common prefix before any model is loaded or scored."""
    from assets import fetch_file
    from frontier_games import _candidates
    work,folder = Path(work),Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.panel.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=folder/'panel.json'
        history, stamp = historical_cases(work)
        settings=dict(schema=1, seed=SEED, requested_count=count, history=stamp,
                      tokenizers={m:get_model(m).revision for m in PAPER_MODELS},
                      max_prompt_length=MAX_LENGTH, dimensions=list(DIMENSIONS),
                      offsets_windows_per_source_dimension=WINDOWS_PER_SOURCE_AND_DIMENSION,
                      sources={t:s.sha256 for t,s in DATASETS.items()} | {'multirc':SOURCES['eraser_multirc.tar.gz'][1]},
                      pilot_exclusions_sha256=identity({k:sorted(v) for k,v in prior_exclusions().items()}))
        if path.exists():
            panel=_read(path)
            if (identity({k:v for k,v in panel.items() if k!='sha256'}) != panel['sha256'] or
                    any(panel.get(k)!=v for k,v in settings.items())):
                raise ValueError('Existing replication panel differs in design, reference history, or checksum.')
            return panel
        data=work/'data'
        fetch_datasets(data)
        name='eraser_multirc.tar.gz'
        url,digest=SOURCES[name]
        fetch_file(url,data/name,digest)
        candidates=list(_candidates(work,SEED))
        rows, audit = select_cases(candidates,history,tokenizers(work),_hellaswag_documents(work),count)
        if not rows:
            raise ValueError(f'No eligible three-model deletion games: {audit}')
        panel=dict(**settings, cases=rows, shortfall=count-len(rows), **audit)
        panel['sha256']=identity(panel)
        save(path,panel)
        return panel


def model_cases(panel, model_key):
    if model_key not in PAPER_MODELS:
        raise ValueError(f'Unexpected replication model {model_key}')
    return [dict({k:v for k,v in row.items() if k!='geometry'}, **row['geometry'][model_key]) for row in panel['cases']]
