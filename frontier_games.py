"""Finite token games and physical inference accounting for the local fidelity study."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np

from dataset import DATASETS, _documents, _parse, choice_token_ids, format_example
from frontier_protocol import DIRECT
from scaling_data import _case, _positions, formatted_case, prepare_case
from scaling_eval import FitLimit


INTERVENTIONS = ('all_placeholder', 'all_contextual', 'informative_placeholder',
                 'informative_contextual', *DIRECT, 'all_uniform', 'all_zipf')
CONTENT = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}
NEGATION = {'no', 'not', "n't", 'never', 'none', 'without', 'neither', 'nor'}


def _hash(*args):
    return sha256(json.dumps(args, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass
class Resources:
    work_dir: Path
    model: object
    adapter: object
    batch_size: int
    provenance: dict
    case_cache: dict = field(default_factory=dict)
    certify_attention: bool = False


def load_resources(work_dir, model_key='qwen', device='auto', batch_size=16):
    """Use the already prepared study checkpoint, parser, WordNet and frequency corpus."""
    import spacy
    from types import SimpleNamespace
    from assets import checkpoint_info, checkpoint_path, digest, WORDNET_SHA, WIKITEXT_SHA
    from model import NextTokenModel
    from interventions import DonorSampler, WordNet, corpus_frequencies

    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    work = Path(work_dir)
    path = checkpoint_path(work, model_key)
    spec, provenance = checkpoint_info(path, model_key)
    freq = work / 'data/wikitext_train.parquet'
    lex = work / 'lexicons/corpora/wordnet.zip'
    from adapter import wordnet_path
    if not lex.is_file():
        lex = wordnet_path()
    if digest(lex) != WORDNET_SHA or digest(freq) != WIKITEXT_SHA:
        raise ValueError('The lexical source or frequency corpus differs from the pinned input')
    model = NextTokenModel(path, device=device, dtype='auto', spec=spec)
    nlp = spacy.load('en_core_web_sm')
    sampler = DonorSampler(model.tokenizer, corpus_frequencies(model.tokenizer, freq, model.vocab),
                           context_alternatives=WordNet(lex))
    provenance.update(wordnet_sha256=WORDNET_SHA, wikitext_sha256=WIKITEXT_SHA,
                      parser=nlp.meta.get('version'), device=model.device, dtype=str(model.dtype))
    return Resources(work, model, SimpleNamespace(sampler=sampler, nlp=nlp), batch_size, provenance)


def _annotated_windows(case):
    """One/two full sentence excerpts. Keep original answer/question and report evidence coverage."""
    a, b = case['mutable_span']
    passage = case['text'][a:b]
    source_sentences = case.get('sentence_spans')
    boundaries = ([lo-a for lo,_ in source_sentences] if source_sentences else
                  [0, *(m.end() for m in re.finditer(r'(?<=[.!?])\s+', passage))])
    boundaries.append(len(passage))
    for i, start in enumerate(boundaries[:-1]):
        for finish in boundaries[i+1:i+3]:
            end = start + len(passage[start:finish].rstrip())
            if end <= start or end-start > 150:
                continue
            excerpt = passage[start:end]
            spans = [(max(a+start, lo)-start, min(a+end, hi)-start) for lo,hi in case['evidence_spans']
                     if lo < a+end and a+start < hi]
            if not spans:
                continue
            whole = sum(hi-lo for lo,hi in case['evidence_spans'])
            coverage = sum(hi-lo for lo,hi in spans) / whole
            origin = {k:v for k,v in case.items() if k!='sentence_spans'}
            yield dict(origin, id='multirc-frontier-'+_hash(case['id'],start,end)[:20],
                       text=case['text'][:a]+excerpt+case['text'][b:], mutable_span=[a, a+len(excerpt)],
                       evidence_spans=spans, view='complete_sentence_excerpt',
                       annotated_source_id=case['id'], source_evidence_fraction=coverage)


def _candidates(work, seed):
    from fair_design import source_manifest
    from scaling_data import _multirc_cases
    data = work/'data'
    for task, source in DATASETS.items():
        for ex in _parse(task, _documents(data/source.filename)):
            fmt = format_example(ex)
            yield _case(task, ex.stable_id, ex.context, fmt.text, fmt.mutable_span, fmt.labels, ex.correct)
    # Use immutable annotated passages saved by the scaling study, or the ERASER release.
    raw = data/'eraser_multirc.tar.gz'
    if raw.is_file():
        from assets import digest
        from scaling_data import SOURCES
        if digest(raw) != SOURCES[raw.name][1]:
            raise ValueError('MultiRC archive differs from the pinned ERASER release')
        previous = _multirc_cases(raw, seed, full_passages=True)
    else:
        prior, _ = source_manifest(work)
        previous = prior['cases']
    seen = set()
    for c in previous:
        if c['task'] != 'multirc':
            continue
        for candidate in _annotated_windows(c):
            key = (c['passage_id'], candidate['text'])
            if key not in seen:
                seen.add(key)
                yield candidate


def build_manifest(resources, seed=20261211, *, cases_per_bin=4, exclude_passages=()):
    """Outcome-blind, exact-token strata. Return plain JSON ready to freeze before inference."""
    from itertools import islice
    tokenizer = resources.model.tokenizer
    wanted = (6, 8, 10, 12)
    buckets = defaultdict(list)
    cases = iter(_candidates(resources.work_dir,seed))
    while chunk := list(islice(cases, 128)):
        encoded = tokenizer([c['text'] for c in chunk], add_special_tokens=False,
                            return_offsets_mapping=True, verbose=False)
        for c, offsets in zip(chunk, encoded['offset_mapping'], strict=True):
            positions = _positions(offsets, c['mutable_span'])
            d = len(positions)
            if d in wanted:
                ev = {p for span in c['evidence_spans'] for p in _positions(offsets, span)}
                buckets[d].append(dict(c, d=d, target_d=d, gold=int(c['correct']), L_raw=len(offsets),
                                       evidence_contrast=bool(ev and set(positions)-ev)))
    if cases_per_bin < 1:
        raise ValueError('cases_per_bin must be positive')
    used = set(exclude_passages)
    taken = []
    for d in wanted:
        selected = []
        for i in range(cases_per_bin):
            pool = [c for c in buckets[d] if c['passage_id'] not in used]
            if not pool:
                raise ValueError(f'Insufficient distinct passages with exactly {d} tokens')
            # Reserve a held-out annotated example in a bin if available. Select before looking
            # at predictions. A mix of annotated and non-annotated tokens permits evidence AP.
            used_tasks = [x['task'] for x in selected]
            case = min(pool, key=lambda c: (i==1 and c['task']!='multirc', i==0 and c['task']=='multirc',
                           used_tasks.count(c['task']), c['task']=='multirc' and not c['evidence_contrast'],
                           _hash(seed,d,i,c['id'])))
            used.add(case['passage_id'])
            selected.append(case)
            taken.append(dict(case,split='development' if i==0 else 'evaluation'))
    return taken


def _informative(nlp, case, offsets, positions):
    a,b = case['mutable_span']
    spans = [(a+t.idx, a+t.idx+len(t)) for t in nlp(case['text'][a:b])
             if t.pos_ in CONTENT or t.ent_type_ or t.like_num or t.dep_=='neg' or t.lower_ in NEGATION]
    found = {i for span in spans for i in _positions(offsets, span)}
    return tuple(i for i in positions if i in found)


def _key(row):
    row = np.asarray(row, dtype='<i4')
    if row.ndim != 1:
        raise ValueError('A physical response key requires a one-dimensional sequence')
    # -1 is compacted; -2-token_id records both a hidden key and its original position.
    return row[row != -1].tobytes()


def _padded(rows, size):
    """Keep every device matrix at one batch shape; repeated rows never increase Q."""
    if not 0 < len(rows) <= size:
        raise ValueError('Invalid physical batch size')
    return rows if len(rows)==size else np.concatenate((rows,np.repeat(rows[-1:],size-len(rows),axis=0)))


class _NativeAtFixedBatch:
    """PromptOracle needs one intact row to choose output IDs using the certified kernel."""
    def __init__(self, model, size):
        self.inner, self.size = model, size

    def __getattr__(self, attr):
        return getattr(self.inner,attr)

    def logits(self, rows):
        return self.inner.logits(_padded(np.asarray(rows),self.size))[:len(rows)]


def _same_shape_check(points, size, read, guard):
    """Score existing rows at different physical batch positions and with different companions."""
    guard()
    one = np.stack([read(row[None,:])[0] for row in points])
    ref, mixed = [], []
    for i, row in enumerate(points):
        guard()
        ref.append(read(np.repeat(row[None,:],size,axis=0))[size//2])
    for i in range(0,len(points),size):
        guard()
        piece = points[i:i+size]
        batch = points[np.arange(size)%len(points)].copy()
        batch[-len(piece):] = piece[::-1]
        mixed.extend(read(batch)[-len(piece):][::-1])
    ref = np.stack(ref)
    mixed = np.stack(mixed)
    diff = np.abs(ref-mixed)
    return dict(max_padded_difference=float(diff.max()),
                max_padded_tv=float(.5*diff[:,:129].sum(axis=1).max()),
                max_singleton_difference=float(np.abs(one-mixed).max()),
                max_singleton_tv=float(.5*np.abs(one[:,:129]-mixed[:,:129]).sum(axis=1).max()),
                passed=bool(diff.max()<=1.e-6 and .5*diff[:,:129].sum(axis=1).max()<=1.e-5))


def _certify_model_batch(model, oracle, ids, positions, placeholder, size, *, attention=False):
    """Certify all physical sequence lengths before a prompt's first fit or shared cache hit."""
    start = monotonic()
    before = model.counters()
    def read(points):
        views, _ = oracle._views(model.logits(points),False)
        return np.column_stack((views['top128_other'],views['choice_raw_probability']))
    samples = []
    swaps = [ids.copy() for _ in range(min(3,len(positions)+1))]
    for j in range(1,len(swaps)):
        swaps[j][positions[j-1]] = placeholder
    samples.append(np.stack(swaps))
    for removed in range(1,len(positions)+1):
        rows = [np.delete(ids,np.roll(positions,-j)[:removed]) for j in range(min(len(positions),3))]
        samples.append(np.unique(rows,axis=0))
    if attention:
        # A visible-only row shares a physical batch with rows having internal gaps.
        # Include them together so the regression checks both execution paths.
        points = [ids.copy()]
        for dropped in (positions[:1], positions[::2], positions):
            row = ids.copy()
            row[list(dropped)] = -2-row[list(dropped)]
            points.append(row)
        samples.append(np.stack(points))
    def check(n):
        return [dict(length=rows.shape[1],**_same_shape_check(rows,n,read,lambda:None)) for rows in samples]
    tests = check(size)
    use = size if all(t['passed'] for t in tests) else 1
    fallback = check(1) if use != size else []
    if not all(t['passed'] for t in fallback) or (size==1 and not all(t['passed'] for t in tests)):
        raise RuntimeError('The singleton model response is not repeatable on this device')
    after = model.counters()
    return dict(requested_batch_size=size,batch_size=use,mode='fixed_padded',checks=tests,
                fallback_checks=fallback,max_abs_tolerance=1.e-6,max_tv_tolerance=1.e-5,
                seconds=monotonic()-start, cost={k:after[k]-v for k,v in before.items()})


class PhysicalMeter:
    """Distinct non-padded sequences per method. Optional numerical replay has a separate meter."""

    def __init__(self, game, budget=None, guard=None, shared=None):
        self.game, self.budget = game, budget
        self.guard = guard or (lambda: None)
        self.shared, self.table = shared, {}
        self.model_rows = self.model_forwards = self.model_tokens = self.logical_requests = 0
        self.replay_rows = self.cold_tokens = self.padded_rows = 0
        self.model_seconds = 0.
        self.started = monotonic()
        # Every method needs this physical prompt to select its output coordinates.
        self.packed([game.recipient])

    @property
    def queries(self):
        return len(self.table)

    def keys(self, keys):
        self.guard()
        self.logical_requests += len(keys)
        missing = dict.fromkeys(k for k in keys if k not in self.table)
        if self.budget is not None and self.queries + len(missing) > self.budget:
            raise FitLimit(f'physical row budget {self.budget}')
        groups = defaultdict(list)
        for k in missing:
            if not k:
                raise ValueError('The fixed prompt scaffold cannot be empty')
            if self.shared is not None and k in self.shared:
                self.table[k] = self.shared[k]
                self.replay_rows += 1
                self.cold_tokens += len(k)//4 + self.game.bos
            else:
                groups[len(k)].append(k)
        for length, parts in groups.items():
            for i in range(0,len(parts),self.game.batch_size):
                self.guard()
                keys_batch = parts[i:i+self.game.batch_size]
                rows = np.frombuffer(b''.join(keys_batch),dtype='<i4').reshape(len(keys_batch),length//4).copy()
                tick = monotonic()
                evaluated = _padded(rows,self.game.batch_size)
                values = self.game.evaluate_physical(evaluated)[:len(rows)]
                self.model_seconds += monotonic()-tick
                if len(values) != len(keys_batch):
                    raise RuntimeError('Model returned the wrong number of rows')
                self.model_rows += len(evaluated)
                self.padded_rows += len(evaluated)-len(rows)
                self.model_forwards += 1
                self.model_tokens += evaluated.size + self.game.bos * len(evaluated)
                self.cold_tokens += rows.size + self.game.bos * len(rows)
                for k, v in zip(keys_batch, values, strict=True):
                    self.table[k] = v
                    if self.shared is not None:
                        self.shared[k] = v
        return np.stack([self.table[k] for k in keys])

    def packed(self, rows):
        return self.keys([_key(r) for r in rows])

    def evaluate(self, rows):
        return self.packed(rows)[:, :129]

    def counters(self):
        return dict(queries=self.queries, model_rows=self.model_rows, model_forwards=self.model_forwards,
                    model_tokens=self.model_tokens, model_seconds=self.model_seconds, cold_tokens=self.cold_tokens,
                    logical_requests=self.logical_requests, replay_rows=self.replay_rows, padded_rows=self.padded_rows,
                    seconds=monotonic()-self.started)


class FrontierGame:
    def __init__(self, resources, case, intervention, positions, anchors, fresh, oracle, geometry, metadata):
        self.oracle = oracle
        self.batch_size = metadata.get('batch_protocol', {}).get('batch_size',resources.batch_size)
        self.intervention, self.case = intervention, case
        self._geometry = {}
        self.bos = int(resources.model.bos_token_id is not None)
        self.positions = tuple(map(int,positions))
        self.groups = tuple((p,) for p in self.positions)
        self.anchors, self.fresh_anchors = anchors, fresh
        fit_keys = {_key(row) for row in anchors}
        unseen = {_key(row):row for row in fresh if _key(row) not in fit_keys} if intervention not in DIRECT else {}
        self.unseen_anchors = np.stack(list(unseen.values())) if unseen else fresh[:0]
        self.recipient = anchors[0].copy()
        self.baseline = anchors[1].copy() if intervention in DIRECT else None
        self.native_key = _key(self.recipient)
        self.d = len(self.groups)
        self.gold = int(case['correct'])
        self.metadata = dict(metadata, id=case['id'], intervention=intervention, d=self.d,
                             d_passage=geometry['d'], L=geometry['L_raw']+self.bos,
                             gold=self.gold, native=oracle.native, positions=list(self.positions),
                             evidence_feature_indices=[i for i,p in enumerate(self.positions) if p in geometry['evidence_positions']],
                             evidence_positions=geometry['evidence_positions'], offsets=geometry['offsets'],
                             genuinely_unseen_donors=len(self.unseen_anchors))

    def meter(self,budget=None,guard=None,shared=None):
        return PhysicalMeter(self,budget,guard,shared)

    def evaluate_physical(self,rows):
        views, _ = self.oracle._views(self.oracle.model.logits(rows),False)
        return np.column_stack((views['top128_other'],views['choice_raw_probability']))

    def _keys(self, masks, bank=None):
        if bank is None:
            bank = self.anchors
        if isinstance(bank,(int,np.integer)):
            if not 1 <= int(bank) <= len(self.anchors):
                raise ValueError('Anchor bank prefix outside the fit bank')
            bank = self.anchors[:bank]
        if self.intervention in DIRECT:
            bank = self.baseline[None,:]
        elif np.asarray(bank).ndim != 2 or np.asarray(bank).shape[1:] != self.recipient.shape or not len(bank):
            raise ValueError('Invalid donor bank')
        # Cache only the fixed intervention geometry (token IDs, never predictions).
        # The same small coalition is requested many times across orders and budgets.
        cache = self._geometry.setdefault(np.ascontiguousarray(bank,dtype='<i4').tobytes(), {})
        keys = []
        for m in masks:
            if not isinstance(m,(int,np.integer)) or not 0 <= int(m) < 1<<self.d:
                raise ValueError(f'Coalition {m} outside 0..{(1<<self.d)-1}')
            if m not in cache:
                selected = [p for i,p in enumerate(self.positions) if (int(m)>>i)&1]
                rows = bank.copy()
                rows[:, selected] = self.recipient[selected]
                cache[m] = tuple(_key(row) for row in rows)
            keys.append(cache[m])
        return keys

    def physical_keys(self,masks,bank=None):
        return {key for row in self._keys(masks,bank) for key in row}

    def _blocks(self, masks, meter, bank):
        keys = self._keys(masks, bank)
        if not keys:
            raise ValueError('At least one coalition is required')
        shape = len(keys), len(keys[0]), -1
        return meter.keys([key for part in keys for key in part]).reshape(shape)

    def values(self,masks,meter,bank=None):
        return self._blocks(masks,meter,bank)[:,:,:129].mean(axis=1,dtype=np.float64)

    def answer_values(self,masks,meter,bank=None):
        return self._blocks(masks,meter,bank)[:,:,129:].mean(axis=1,dtype=np.float64)

    def answer_details(self,masks,meter,bank=None):
        blocks = self._blocks(masks,meter,bank)
        raw = blocks[:,:,129:]
        alternative = np.delete(raw,self.gold,axis=-1).max(axis=-1)
        return dict(choice_raw=raw,choice_correct=raw.argmax(axis=-1)==self.gold,
                    choice_margin=raw[:,:,self.gold]-alternative, model_values=blocks[:,:,:129])


def _banks(ids, positions, candidates, sampler, intervention, seed):
    law = dict(placeholder='mask', contextual='coherent',uniform='uniform',zipf='zipf').get(intervention.split('_')[-1])
    fit,fresh = [],[]
    for phase in ('fit','fresh'):
        pattern_rng = np.random.default_rng(int(_hash(seed,phase,'positions')[:16],16))
        draw_rng = np.random.default_rng(int(_hash(seed,phase,law,'values')[:16],16))
        bank = []
        for fraction in (0., 1., .50, .75, .25, 1., .50, .75):
            row = ids.copy()
            if fraction and positions:
                edited = pattern_rng.choice(positions,size=max(1,round(fraction*len(positions))),replace=False)
                for p in edited:
                    if law!='coherent' or candidates[p]:
                        if intervention=='deletion':
                            row[p] = -1
                        elif intervention=='attention':
                            row[p] = -2-ids[p]
                        else:
                            row[p] = sampler._draw(int(ids[p]),law,candidates[p],1,draw_rng)[0]
            bank.append(row)
        (fit if phase=='fit' else fresh).extend(bank)
    return np.stack(fit), np.stack(fresh)


def make_game(resources, case, intervention, seed=20261211):
    if intervention not in INTERVENTIONS:
        raise ValueError(f'Unknown intervention {intervention!r}')
    attention = intervention=='attention'
    certify_attention = attention or resources.certify_attention
    cache_key = (case['id'], certify_attention)
    if cache_key not in resources.case_cache:
        from model import PromptOracle
        prepared, geom = prepare_case(case, resources.adapter, 'all')
        informative = _informative(resources.adapter.nlp,case,geom['offsets'],geom['passage_positions'])
        choice = choice_token_ids(resources.model.tokenizer,formatted_case(case))
        targets = {'top128_other','choice_raw_probability'}
        preliminary = PromptOracle(resources.model,prepared.ids,choice,case['correct'],targets=targets)
        protocol = _certify_model_batch(resources.model,preliminary,prepared.ids,geom['passage_positions'],
                                        int(resources.adapter.sampler.mask_ids[0]),resources.batch_size,
                                        attention=certify_attention)
        oracle = PromptOracle(_NativeAtFixedBatch(resources.model,protocol['batch_size']),prepared.ids,choice,
                              case['correct'],targets=targets)
        resources.case_cache[cache_key] = (case['text'],prepared,geom,informative,oracle,protocol)
    original, prep, geom, informative, oracle, protocol = resources.case_cache[cache_key]
    if original != case['text']:
        raise ValueError('Different text reuses a prompt ID')
    positions = informative if intervention.startswith('informative') else tuple(geom['passage_positions'])
    if not positions:
        raise ValueError(f'No eligible feature in {case["id"]}/{intervention}')
    case_seed = int(_hash(seed,case['id'],'paired_donors')[:16],16)
    passage_positions = geom['passage_positions']
    anchors, fresh = _banks(prep.ids,passage_positions,prep.candidates,resources.adapter.sampler,intervention,case_seed)
    fixed = sorted(set(passage_positions)-set(positions))
    if fixed:
        anchors[:,fixed] = prep.ids[fixed]
        fresh[:,fixed] = prep.ids[fixed]
    changed = anchors != prep.ids
    fresh_change = fresh != prep.ids
    fit_keys = {_key(row) for row in anchors}
    fresh_keys = {_key(row) for row in fresh}
    meta = dict(seed=case_seed,batch_protocol=protocol,anchor_densities=changed[:,positions].mean(axis=1).tolist(),
                fresh_densities=fresh_change[:,positions].mean(axis=1).tolist(),
                changed_positions=[list(map(int,np.flatnonzero(r))) for r in changed],
                inactive_donor_positions=[p for p in positions if not changed[:,p].any()],
                fit_unique_anchors=len(fit_keys), fresh_unique_anchors=len(fresh_keys),
                shared_distinct_anchor_rows=len(fit_keys&fresh_keys), shared_intact_anchor=True,
                anchor_ids=anchors.tolist(), fresh_anchor_ids=fresh.tolist(),
                replacements={str(p):list(prep.candidate_text.get(p,())) for p in positions},
                feature_labels=[resources.model.tokenizer.decode([int(prep.ids[p])]) for p in positions])
    if intervention=='deletion':
        tokenizer = resources.model.tokenizer
        rows = [np.frombuffer(_key(r),dtype='<i4').tolist() for r in anchors]
        meta['decode_retokenize_checks'] = len(rows)
        meta['decode_retokenize_changed'] = sum(tokenizer.encode(tokenizer.decode(r,clean_up_tokenization_spaces=False),
                                                 add_special_tokens=False)!=r for r in rows)
    if attention:
        meta['attention_mask_semantics'] = 'native 2D key visibility; intact token IDs and absolute positions; fixed length'
        meta['masked_anchor_encoding'] = '-2-token_id means attention_mask=0; nonnegative IDs mean visible'
        meta['recurrent_steps_preserved'] = resources.model.spec.model_type=='qwen3_5'
    return FrontierGame(resources,case,intervention,positions,anchors,fresh,oracle,geom,meta)
