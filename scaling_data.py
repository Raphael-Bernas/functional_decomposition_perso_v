"""Passage-matched data, token geometry and empirical interventions for the scaling study."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from itertools import combinations
from pathlib import Path
import re
import tarfile

import numpy as np

from assets import digest, fetch_file
from dataset import (DATASETS, FormattedExample, _documents, _parse, fetch_datasets,
                     format_example, source_manifest)
from interventions import DONOR_LAWS, GROUPINGS

TARGET_LENGTHS = (8, 16, 32, 64, 96, 128)
SOURCES = {
    'race_validation.parquet': (
        'https://huggingface.co/datasets/ehovy/race/resolve/2fec9fd81f1dc971569a9b729c43f2f0e6436637/all/validation-00000-of-00001.parquet',
        '2b3668ef8556831d174fab9cf9a7557e565a312034bce715a28e116903fa6a53'),
    'eraser_multirc.tar.gz': (
        'https://www.eraserbenchmark.com/zipped/multirc.tar.gz',
        '7d3364fad630d0949b40cc5c4b9fd7fac0ec9ebb3a31ffa92a491e3883edd826'),
}
SMALL_GROUPINGS = (*GROUPINGS, 'agreed_semantic', 'adaptive_rebuild')
LONG_GROUPINGS = ('position', 'word', 'syntax', 'agreed_potential', 'random_matched')


def _hash(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def formatted_case(case):
    return FormattedExample(case['text'], tuple(case['mutable_span']), tuple(case['labels']),
                            case['labels'][case['correct']], case['id'])


def _case(task, identifier, passage, text, span, labels, correct, evidence=(), view='whole'):
    return dict(id=task + '-' + _hash(identifier, view)[:20], task=task, source_id=identifier,
                passage_id=_hash(' '.join(passage.split())), text=text, mutable_span=list(span),
                labels=list(labels), correct=int(correct), evidence_spans=list(evidence), view=view)


def _reading_case(task, identifier, whole_passage, passage, question, choices, correct,
                  evidence=(), view='whole'):
    prefix = 'Read the passage and choose the best answer. Respond with its option letter.\n\n'
    labels = tuple('ABCDE'[:len(choices)])
    options = '\n'.join(f'{c}. {option}' for c, option in zip(labels, choices, strict=True))
    text = f'{prefix}{passage}\n\n{question}\n\n{options}\n\nAnswer:'
    spans = [(len(prefix) + a, len(prefix) + b) for a, b in evidence]
    return _case(task, identifier, whole_passage, text, (len(prefix), len(prefix)+len(passage)),
                 labels, correct, spans, view)


def _multirc_cases(path, seed, *, full_passages=False):
    # The release is whitespace-tokenized. Build the passage from exactly those tokens
    # and keep character offsets in that same rendering. Never extract files to disk.
    with tarfile.open(path, 'r:gz') as archive:
        lookup = {name: archive.getmember(name) for name in archive.getnames()
                  if name.startswith('multirc/docs/')}
        for split in ('val', 'test'):
            with archive.extractfile(f'multirc/{split}.jsonl') as stream:
                annotations = defaultdict(list)
                for line in stream:
                    row = json.loads(line)
                    annotations[row['annotation_id'].rsplit(':', 2)[0]].append(row)
            for docid, rows in annotations.items():
                with archive.extractfile(lookup['multirc/docs/' + docid]) as stream:
                    lines = [' '.join(line.decode().split()) for line in stream]
                lines = [line for line in lines if line]
                whole = ' '.join(lines)
                offsets = [(m.start(), m.end()) for m in re.finditer(r'\S+', whole)]
                # Choose a question/candidate prior to inspecting rationale or model outputs.
                row = min(rows, key=lambda a: _hash(seed, a['annotation_id']))
                evidence_sets = []
                for group in row['evidences']:
                    spans = []
                    for item in group:
                        lo, hi = item['start_token'], item['end_token']
                        if item['docid'] != docid or not 0 <= lo < hi <= len(offsets):
                            raise ValueError(f'Invalid MultiRC evidence in {docid}')
                        a, b = offsets[lo][0], offsets[hi-1][1]
                        if whole[a:b].split() != item['text'].split():
                            raise ValueError(f'MultiRC evidence text mismatch in {docid}')
                        spans.append((a, b))
                    if spans:
                        evidence_sets.append(spans)
                question, candidate = row['query'].split(' || ', 1)
                question += f'\nCandidate answer: {candidate}\nIs the candidate answer correct?'
                if not evidence_sets:
                    continue
                if full_passages:
                    spans = sorted({span for group in evidence_sets for span in group})
                    case = _reading_case('multirc', split+'/'+row['annotation_id'], whole,
                                        whole, question, ('No', 'Yes'),
                                        row['classification']=='True', spans, 'whole')
                    a = case['mutable_span'][0]
                    sentence_spans = []
                    for line in lines:
                        sentence_spans.append((a,a+len(line)))
                        a += len(line)+1
                    yield dict(case,sentence_spans=sentence_spans)
                    continue
                ends = np.cumsum([len(line)+1 for line in lines])-1
                starts = [0, *(int(end)+1 for end in ends[:-1])]
                for idx, start in enumerate(starts):
                    for length in ends[idx:]:
                        end = int(length)
                        excerpt = whole[start:end]
                        if len(excerpt.split()) > 180:
                            break
                        # Sentence-boundary windows retain a complete annotated rationale;
                        # excerpt selection never uses model outputs. Rebase evidence before
                        # translating to prompt offsets. Every window shares its full passage ID.
                        complete = [s for s in evidence_sets
                                    if all(start<=a and b<=end for a,b in s)]
                        if complete:
                            spans = sorted({(a-start,b-start) for group in complete for a,b in group})
                            view = 'whole' if start==0 and end==len(whole) else f'evidence_preserving_window:{start}:{end}'
                            yield _reading_case('multirc', split+'/'+row['annotation_id'], whole,
                                                excerpt, question, ('No', 'Yes'),
                                                row['classification']=='True', spans, view)



def _all_cases(data_dir, seed):
    for task, source in DATASETS.items():
        for ex in _parse(task, _documents(data_dir / source.filename)):
            fmt = format_example(ex)
            yield _case(task, ex.stable_id, ex.context, fmt.text, fmt.mutable_span, fmt.labels, ex.correct)
    # Restrict to one question per article, without consulting predictions or answer labels.
    articles = defaultdict(list)
    for row in _documents(data_dir/'race_validation.parquet'):
        articles[' '.join(row['article'].split())].append(row)
    for passage, rows in articles.items():
        row = min(rows, key=lambda r: _hash(seed, r['example_id'], r['question']))
        yield _reading_case('race', row['example_id'] + '/' + _hash(row['question'])[:16],
                            passage, passage, row['question'], row['options'], 'ABCD'.index(row['answer']))
    yield from _multirc_cases(data_dir/'eraser_multirc.tar.gz', seed)


def _positions(mapping, span):
    # Byte-BPE may include a leading separator in the first token. Intersect the actual
    # passage rather than dropping its first word; wrappers stay fixed at token boundaries.
    a, b = span
    return tuple(i for i, (l, h) in enumerate(mapping) if l < b and h > a and h > l)


def choose_cases(candidates, tokenizers, seed, counts, calibration_per_bin):
    if len(counts) != len(TARGET_LENGTHS) or min(counts) < 1 or calibration_per_bin < 1:
        raise ValueError('Provide a positive evaluation count for every length and calibration examples')
    if not tokenizers:
        raise ValueError('At least one named tokenizer is required')
    buckets = defaultdict(list)
    for offset in range(0, len(candidates), 96):
        batch = candidates[offset:offset+96]
        geom = [dict() for _ in batch]
        for name, tokenizer in sorted(tokenizers.items()):
            enc = tokenizer([c['text'] for c in batch], add_special_tokens=False,
                            return_offsets_mapping=True, verbose=False)
            for c, g, mapping in zip(batch, geom, enc['offset_mapping'], strict=True):
                g[name] = {'d': len(_positions(mapping, c['mutable_span'])), 'L_raw': len(mapping)}
        for case, g in zip(batch, geom, strict=True):
            ds = [m['d'] for m in g.values()]
            target = min(TARGET_LENGTHS, key=lambda d: abs(d - np.mean(ds)))
            if any(abs(d-target) > max(3, round(.18*target)) for d in ds):
                continue
            buckets[target].append(case | {'target_d': target, 'geometry': g})
    taken = set()
    chosen = []

    def add(case, split):
        taken.add(case['passage_id'])
        chosen.append(case | {'split': split})

    # Secure real 128-player examples before easier strata can consume those passages.
    order = sorted(tokenizers, key=lambda name: (name != 'gemma', name))
    for split, names in [('evaluation', order), ('calibration', order[:1])]:
        for name in names:
            if any(c['split']==split and c['target_d']==128 and c['geometry'][name]['d']==128 for c in chosen):
                continue
            exact = [c for c in buckets[128] if c['passage_id'] not in taken and c['geometry'][name]['d']==128]
            if not exact:
                raise ValueError(f'No unused passage with exactly 128 positions for {name} ({split})')
            add(min(exact, key=lambda c: _hash(seed, split, c['id'])), split)

    for split, quotas in [('calibration', [calibration_per_bin]*len(counts)), ('evaluation', counts)]:
        for target, quota in zip(TARGET_LENGTHS, quotas, strict=True):
            have = [c for c in chosen if c['split']==split and c['target_d']==target]
            pool = sorted(buckets[target], key=lambda c: _hash(seed, split, c['id']))
            for _ in range(max(0, quota-len(have))):
                available = [c for c in pool if c['passage_id'] not in taken]
                if not available:
                    raise ValueError(f'Not enough disjoint examples for {split}, d near {target}')
                # Cover data sources before repeating them; give annotated and long data
                # priority in equal-count ties where their eligible pool is much narrower.
                case = min(available, key=lambda c: (sum(h['task']==c['task'] for h in have),
                           c['task'] not in ('multirc','race'), c['task']!='multirc'))
                add(case, split)
                have.append(case)
    return chosen


def build_manifest(data_dir, tokenizers, seed=2026, counts=(12,12,10,8,6,4), calibration_per_bin=2):
    data_dir = Path(data_dir)
    fetch_datasets(data_dir)
    for filename, (url, checksum) in SOURCES.items():
        fetch_file(url, data_dir/filename, checksum)
    cases = choose_cases(list(_all_cases(data_dir, seed)), tokenizers, seed, counts, calibration_per_bin)
    provenance = source_manifest(data_dir)
    provenance.update({filename: {'upstream_url': url, 'sha256': digest(data_dir/filename)}
                       for filename, (url, _) in SOURCES.items()})
    return dict(seed=seed, cases=cases, sources=provenance, target_lengths=TARGET_LENGTHS,
                tokenizer_names=sorted(tokenizers), evaluation_counts=list(counts),
                calibration_per_bin=calibration_per_bin,
                selection='Passage-disjoint seeded selection without model outputs. MultiRC natural sentence-boundary windows require one complete annotated rationale.')


def prepare_case(case, adapter, panel):
    if panel not in ('all','matched'):
        raise ValueError(f'Unknown intervention panel {panel!r}')
    sampler = adapter.sampler
    text, span = case['text'], case['mutable_span']
    encoded = sampler.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    mapping = encoded['offset_mapping']
    positions = _positions(mapping, span)
    prep = sampler.prepare(text, editable_span=span, max_positions=None, nlp=adapter.nlp)
    if panel=='all':
        prep = replace(prep, active=positions, scope_positions=positions,
                       candidates={i: prep.candidates.get(i, ()) for i in positions},
                       candidate_text={i: prep.candidate_text.get(i, ()) for i in positions})
    evidence = sorted({p for s in case['evidence_spans'] for p in _positions(mapping, s)})
    return prep, dict(d=len(positions), L_raw=len(mapping), active_positions=list(prep.active),
                      passage_positions=list(positions), coherent_positions=list(prep.eligible),
                      matched_fraction=len(prep.eligible)/len(positions) if positions else 0,
                      offsets=mapping, evidence_positions=evidence)


def make_banks(prepared, adapter, law, seed, density='standard', anchors=8, holdout=4, calibration=8):
    if density not in ('standard', 'full_control'):
        raise ValueError(f'Unknown donor density {density!r}')
    if law=='coherent' and any(not prepared.candidates.get(i) for i in prepared.active):
        raise ValueError('Coherent intervention requires the matched token panel')
    sampler = adapter.sampler
    def draw(key):
        rows, audit = sampler.banks(prepared, law, seed=key, anchors=anchors, holdout=holdout,
                                    calibration=calibration, fraction=5/6)
        if density == 'full_control':
            # Mix fully edited and ordinary rows, preserving the intact training anchor.
            rng = np.random.default_rng(int(_hash(key,'full')[:16],16))
            for phase, part in rows.items():
                start = 1 if phase=='anchors' else 0
                for i in range(start,len(part),2):
                    for position in prepared.active:
                        if part[i,position]==prepared.ids[position]:
                            part[i,position] = sampler._draw(int(prepared.ids[position]), law,
                                                            prepared.candidates[position], 1, rng)[0]
        # Always measure the final physical inputs, including collisions and full-row edits.
        measured = {}
        previous = set()
        for phase, part in rows.items():
            edits = part[:,prepared.active] != prepared.ids[list(prepared.active)]
            keys = [r.tobytes() for r in part]
            measured[phase] = dict(changes_per_row=edits.sum(axis=1).tolist(),
                                   actual_fraction=float(edits.mean()),
                                   coverage=float(edits.any(axis=0).mean()),
                                   unique_rows=len(set(keys)), cross_phase=sum(k in previous for k in keys),
                                   patterns_sha256=sha256(edits.tobytes()).hexdigest())
            previous.update(keys)
        return rows, {'seed':int(key), 'source_design':audit, 'measured':measured}
    rows, fit = draw(seed)
    fresh, audit = draw(int(_hash(seed,'fresh')[:16],16))
    return rows | {'audit_anchors':fresh['anchors']}, {'density': density, 'fit':fit, 'audit':audit}


def condition_specs(case, compact=False):
    target = case['target_d']
    specs = []
    for panel, laws in [('all', DONOR_LAWS[:3]), ('matched',DONOR_LAWS)]:
        groups = ('position',) if panel=='all' else SMALL_GROUPINGS if target<=16 else LONG_GROUPINGS
        if panel=='all' and target>=16:
            groups += tuple(f'contiguous_{n}' for n in (8,16,32) if n < target)
        for law in laws:
            for grouping in groups:
                if compact and grouping not in ('position','word','contiguous_8'):
                    continue
                specs.append((panel,law,grouping,'standard'))
    # A matched full-change sensitivity cell at every length without duplicating all arms.
    specs.append(('all','mask','position','full_control'))
    return specs


def _pair_scores(rows, positions, evaluate, batch_size, guard):
    """Bound intermediate storage independently of d²; dedup and score pairs in blocks."""
    n = len(rows)
    def score(subsets):
        points = np.broadcast_to(rows, (len(subsets),n,*rows.shape)).copy()
        for j, subset in enumerate(subsets):
            points[j][:,:,list(subset)] = rows[:,None,list(subset)]
        unique, inv = np.unique(points.reshape(-1,rows.shape[-1]), axis=0, return_inverse=True)
        chunks = []
        for off in range(0,len(unique),batch_size):
            if guard: guard()
            chunks.append(np.asarray(evaluate(unique[off:off+batch_size]),dtype=np.float64))
        values = np.concatenate(chunks).reshape(len(unique), -1)
        if not np.isfinite(values).all(): raise ValueError('Nonfinite pair calibration output')
        return values[inv.ravel()].reshape(len(subsets),n,n,-1)
    if guard: guard()
    base = np.asarray(evaluate(rows),dtype=float).reshape(1,n,-1)
    singles = [score([(i,)])[0] for i in positions]
    matrices = {key:np.zeros((len(positions),len(positions))) for key in ('strength','energy','potential')}
    from itertools import islice
    pairs = combinations(range(len(positions)),2)
    while block := list(islice(pairs,8)):
        terms = score([(positions[i],positions[j]) for i,j in block])
        for (i,j), term in zip(block,terms,strict=True):
            term = term - singles[i] - singles[j] + base
            a,b = term.mean(axis=1),term.mean(axis=0)
            for key, value in [('strength',np.linalg.norm(a,axis=1).mean()+np.linalg.norm(b,axis=1).mean()),
                               ('potential',np.square(a-b).sum(axis=1).mean()),
                               ('energy',np.square(a).sum(axis=1).mean())]:
                matrices[key][i,j] = matrices[key][j,i] = value
    return {key: matrix.tolist() for key,matrix in matrices.items()}


def make_partition(prepared, adapter, banks, grouping, evaluate, seed, batch_size, guard=None):
    """Pass the original choice-probability evaluator for calibrated grouping; adaptive uses top128."""
    from adapter import CALIBRATED
    if not prepared.active: return (), {'method':grouping}
    if grouping.startswith('contiguous_'):
        n = int(grouping.split('_')[1])
        if n>len(prepared.active): return (), {'method':grouping, 'reason':'too_few_positions'}
        return tuple(tuple(map(int,x)) for x in np.array_split(prepared.active,n)), {'method':grouping}
    if grouping=='adaptive_rebuild':
        from lattice import run_search
        from run import adaptive_partition
        groups = [(p,) for p in prepared.active]
        # Only the small-dimensional matched panel requests adaptive rebuild.
        result = run_search(banks['anchors'],groups,evaluate,reference_cutoff=True,batch_size=batch_size,
                            guard=guard)
        return adaptive_partition(result | {'groups':groups,'job':{'id':'top128_other'}})
    calibrated = None
    if grouping in CALIBRATED and len(prepared.active)>1:
        calibrated = _pair_scores(banks['calibration'],prepared.active,evaluate,batch_size,guard)
    return adapter.groups(prepared,banks['calibration'],grouping,evaluate,seed,guard,batch_size,calibrated)
