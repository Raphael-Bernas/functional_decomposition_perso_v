"""Matched donor laws and fixed partitions for anchor-based token attribution."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from time import monotonic
from zipfile import ZipFile

import numpy as np

DONOR_LAWS = ('mask', 'uniform', 'zipf', 'coherent')
GROUPINGS = ('position', 'word', 'word_type', 'token_id', 'syntax', 'frequency',
             'frequency_fixed', 'frequency_only', 'syntax_fixed', 'function_only',
             'agreed', 'agreed_potential', 'agreed_adjacent', 'random_matched')
PLACEHOLDERS = (' ', ' .', ' ?', ' _', '\n', '.', '0', ',', '?')
RESERVED_VOCAB_ENTRY = re.compile(r'<(?:unused\d+|glitch_pruned_\d+)>')
WORD = re.compile(r"[^\W\d_]+(?:['\N{RIGHT SINGLE QUOTATION MARK}-][^\W\d_]+)*", re.UNICODE)
FUNCTION_POS = frozenset({'ADP', 'AUX', 'CCONJ', 'DET', 'PART', 'PRON', 'SCONJ'})
PROTECTED = frozenset('no not never none neither either all only except without before after more most less least'.split())
# Same-role alternatives for common function words improve the coverage of the
# frequency/syntax conditional designs. They can still change sentence meaning.
FUNCTION_EDITS = {
    'the': ('this', 'that'), 'this': ('the', 'that'), 'that': ('this', 'the'),
    'these': ('those',), 'those': ('these',), 'a': ('one',), 'an': ('one',),
    'and': ('or',), 'or': ('and',), 'but': ('yet',), 'yet': ('but',),
    'while': ('as',), 'since': ('because',), 'because': ('since',),
    'of': ('from',), 'to': ('toward',), 'in': ('inside',), 'on': ('upon',),
    'over': ('above',), 'above': ('over',), 'under': ('below',), 'below': ('under',),
    'he': ('she',), 'she': ('he',), 'him': ('her',), 'her': ('his',), 'his': ('her',),
    'who': ('that',), 'which': ('what',), 'what': ('which',),
    'will': ('would',), 'would': ('could',), 'could': ('would',), 'can': ('could',),
    'must': ('should',), 'should': ('must',), 'may': ('might',), 'might': ('may',),
    'is': ('was',), 'was': ('is',), 'are': ('were',), 'were': ('are',),
    'has': ('had',), 'had': ('has',), 'does': ('did',), 'did': ('does',),
}


def _case(source, candidate):
    if source.isupper():
        return candidate.upper()
    return candidate.capitalize() if source.istitle() else candidate


def _suffixes(word):
    yield word, ''
    if word.endswith('ies') and len(word) > 4:
        yield word[:-3] + 'y', 's'
    for suffix in ('ing', 'ed', 'es', 's'):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            stem = word[:-len(suffix)]
            yield stem, 's' if suffix == 'es' else suffix
            if suffix in ('ed', 'ing'):
                yield stem + 'e', suffix
                if len(stem) > 3 and stem[-1] == stem[-2]:
                    yield stem[:-1], suffix
    if word.endswith('ied') and len(word) > 4:
        yield word[:-3] + 'y', 'ed'


def _inflect(word, suffix):
    if suffix == 'ing' and word.endswith('e') and not word.endswith(('ee', 'ye', 'oe')):
        return word[:-1] + suffix
    if suffix == 'ed' and word.endswith('e'):
        return word + 'd'
    if suffix in ('s', 'ed') and word.endswith('y') and word[-2:-1] not in 'aeiou':
        return word[:-1] + ('ies' if suffix == 's' else 'ied')
    if suffix == 's' and word.endswith(('s', 'x', 'z', 'ch', 'sh')):
        return word + 'es'
    return word + suffix


class WordNet:
    """Lookup in a Princeton WordNet database directory or its unchanged ZIP."""

    def __init__(self, path):
        path = Path(path)
        self.synsets = defaultdict(list)
        if path.is_file():
            with ZipFile(path) as archive:
                lookup = {Path(name).name: name for name in archive.namelist()}
                for pos in ('noun', 'verb', 'adj', 'adv'):
                    with archive.open(lookup[f'data.{pos}']) as stream:
                        self._load(stream, pos)
        else:
            for pos in ('noun', 'verb', 'adj', 'adv'):
                with (path / f'data.{pos}').open('rb') as stream:
                    self._load(stream, pos)

    def _load(self, stream, pos):
        for raw in stream:
            if not raw[:8].isdigit():
                continue
            payload, _, gloss = raw.decode('utf-8', errors='replace').partition('|')
            fields = payload.split()
            count = int(fields[3], 16)
            lemmas = tuple(word for word in fields[4:4+2*count:2] if WORD.fullmatch(word))
            if len(lemmas) < 2:
                continue
            gloss_words = frozenset(WORD.findall(gloss.lower())) - FUNCTION_EDITS.keys()
            synset = (pos, lemmas, gloss_words)
            for lemma in lemmas:
                self.synsets[lemma.lower()].append(synset)

    def alternatives(self, word, context, pos=None):
        normalized = word.lower()
        candidates = dict.fromkeys(FUNCTION_EDITS.get(normalized, ()), 100)
        pos_map = {'NOUN': 'noun', 'VERB': 'verb', 'AUX': 'verb', 'ADJ': 'adj', 'ADV': 'adv'}
        expected = pos_map.get(pos)
        if not candidates or pos not in FUNCTION_POS:
            for lemma, suffix in _suffixes(normalized):
                for rank, (category, words, gloss) in enumerate(self.synsets.get(lemma, ())[:16]):
                    if (expected is not None and category != expected) or (suffix in ('ed', 'ing') and category != 'verb'):
                        continue
                    score = 4*len(context & gloss) - rank/8 - (1 if suffix else 0)
                    for other in words:
                        alternative = _inflect(other.lower(), suffix)
                        candidates[alternative] = max(score, candidates.get(alternative, -float('inf')))
        candidates.pop(normalized, None)
        return [_case(word, candidate) for candidate in sorted(candidates, key=lambda x: (-candidates[x], x))[:8]]


def corpus_frequencies(tokenizer, path, vocab_size=None):
    """Count tokenizer IDs in a parquet text corpus in bounded batches."""
    from pyarrow.parquet import ParquetFile

    counts = np.zeros(vocab_size or len(tokenizer), dtype=np.int64)
    for batch in ParquetFile(path).iter_batches(batch_size=256, columns=['text']):
        texts = [text for text in batch.column(0).to_pylist()
                 if text and text.strip() and not text.lstrip().startswith('=')]
        if texts:
            encoded = tokenizer(texts, add_special_tokens=False, verbose=False)['input_ids']
            ids = np.fromiter((i for row in encoded for i in row), dtype=np.int64)
            counts += np.bincount(ids[ids < len(counts)], minlength=len(counts))
    return counts


@dataclass(frozen=True)
class Prepared:
    ids: np.ndarray
    active: tuple[int, ...]
    eligible: tuple[int, ...]
    candidates: dict[int, tuple[int, ...]]
    candidate_text: dict[int, tuple[str, ...]]
    words: tuple[str, ...]
    token_to_word: tuple[int | None, ...]
    syntax: tuple[tuple[int, ...], ...] | None
    function_positions: tuple[int, ...] | None
    scope_positions: tuple[int, ...]


def _merged_partition(active, links):
    remaining = set(active)
    groups = {i: {i} for i in active}
    for link in links:
        linked = remaining.intersection(link)
        if len(linked) > 1:
            combined = set().union(*(groups[i] for i in linked))
            for i in combined:
                groups[i] = combined
    return tuple(sorted({tuple(sorted(group)) for group in groups.values()}))


def _mapped_groups(active, labels):
    groups = defaultdict(list)
    for i, label in zip(active, labels, strict=True):
        groups[label].append(i)
    return tuple(sorted(tuple(v) for v in groups.values()))


class DonorSampler:
    def __init__(self, tokenizer, frequencies, *, context_alternatives=None, frequency_top=512):
        self.tokenizer = tokenizer
        self.context_alternatives = context_alternatives
        counts = np.asarray(frequencies, dtype=np.float64)
        special = {*tokenizer.all_special_ids}
        # Some fast tokenizers expose only named aliases in all_special_ids.
        special.update(index for index, token in getattr(tokenizer, 'added_tokens_decoder', {}).items()
                       if getattr(token, 'special', False))
        # Gemma keeps unused slots and a renamed pruned token in its ordinary vocabulary.
        eligible_ids = {i for text, i in tokenizer.get_vocab().items()
                        if 0 <= i < len(counts) and i not in special and not RESERVED_VOCAB_ENTRY.fullmatch(text)}
        self.ids = np.array(sorted(eligible_ids), dtype=np.int64)
        self.valid = eligible_ids
        self.mask_ids = np.array(list(dict.fromkeys(
            ids[0] for text in PLACEHOLDERS
            if len(ids := tokenizer.encode(text, add_special_tokens=False)) == 1 and ids[0] in eligible_ids
        )), dtype=np.int64)
        self.zipf_ids = self.ids[counts[self.ids] > 0]
        if len(self.mask_ids) < 3 or len(self.zipf_ids) < 2:
            raise ValueError('Need tokenizer placeholders and empirical frequency support')
        weights = counts[self.zipf_ids]
        self.zipf_cdf = np.cumsum(weights / weights.sum())
        self.zipf_cdf[-1] = 1.
        ranks = np.argsort(-weights, kind='stable')[:frequency_top]
        self.frequent_ids = set(self.zipf_ids[ranks].tolist())

    def prepare(self, text, *, editable_span=None, max_positions=12, selection='local_pairs', nlp=None):
        if selection not in ('local_pairs', 'spread'):
            raise ValueError(f'Unknown editable position selection {selection!r}')
        if max_positions is not None and max_positions < 1:
            raise ValueError('max_positions must be positive')
        start, stop = editable_span or (0, len(text))
        if not 0 <= start < stop <= len(text):
            raise ValueError('Editable context must be a non-empty character span within the prompt')
        encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = np.asarray(encoding['input_ids'], dtype=np.int64)
        offsets = encoding['offset_mapping']
        context = text[start:stop]
        words = tuple(WORD.finditer(context))
        lexical = tuple(match.group() for match in words)
        token_to_word = [None] * len(ids)
        for i, (left, right) in enumerate(offsets):
            if left < start or right > stop or right <= left:
                continue
            overlaps = [w for w, match in enumerate(words) if left < start+match.end() and start+match.start() < right]
            if len(overlaps) == 1 and ids[i] in self.valid:
                token_to_word[i] = overlaps[0]
        scope = tuple(i for i, word in enumerate(token_to_word) if word is not None)
        doc = nlp(context) if nlp is not None else None
        annotations = [] if doc is None else list(doc)
        edits = []
        for i, match in enumerate(words):
            original = match.group()
            pos = next((token.pos_ for token in annotations if token.idx == match.start()), None)
            neighboring = set(word.lower() for word in lexical[max(0, i-6):i+7])
            if isinstance(self.context_alternatives, Mapping):
                candidates = [_case(original, word) for word in self.context_alternatives.get(original.lower(), ())]
            elif self.context_alternatives is not None:
                candidates = self.context_alternatives.alternatives(original, neighboring, pos=pos)
            else:
                candidates = [_case(original, word) for word in FUNCTION_EDITS.get(original.lower(), ())]
            for candidate in candidates:
                edits.append((i, candidate, text[:start+match.start()] + candidate + text[start+match.end():]))
        replacements = defaultdict(dict)
        if edits:
            encoded = self.tokenizer([edit[2] for edit in edits], add_special_tokens=False, verbose=False)['input_ids']
            for (word, alt, _), replacement in zip(edits, encoded, strict=True):
                if len(replacement) != len(ids):
                    continue
                changed = np.flatnonzero(ids != replacement)
                if len(changed) != 1:
                    continue
                pos = int(changed[0])
                token = replacement[pos]
                if token_to_word[pos] == word and token in self.valid:
                    replacements[pos].setdefault(token, alt)
        eligible = tuple(sorted(replacements))
        if max_positions is None or len(eligible) <= max_positions:
            active = eligible
        elif selection == 'spread':
            take = np.linspace(0, len(eligible)-1, max_positions).round().astype(int)
            active = tuple(eligible[i] for i in take)
        else:
            # Cover the full context while keeping nearby eligible positions
            # available for grouping. No model or parser score ranks positions.
            widths = [2]*(max_positions//2) + [1]*(max_positions % 2)
            strata = np.array_split(eligible, len(widths))
            pairs = []
            for stratum, width in zip(strata, widths, strict=True):
                middle = (len(stratum)-width)//2
                pairs.extend(map(int, stratum[middle:middle+width]))
            active = tuple(pairs)
        syntax = function = None
        if doc is not None:
            def overlapping(left, right):
                return [p for p in active if offsets[p][1] > start+left and offsets[p][0] < start+right]

            links = [overlapping(token.idx, token.idx+len(token)) for token in doc]
            links.extend(overlapping(chunk.start_char, chunk.end_char) for chunk in doc.noun_chunks)
            for token in doc:
                if token.pos_ in ('AUX', 'VERB'):
                    joined = overlapping(token.idx, token.idx+len(token))
                    for child in token.children:
                        if child.dep_ in ('aux', 'auxpass', 'neg', 'prt'):
                            joined.extend(overlapping(child.idx, child.idx+len(child)))
                    links.append(joined)
            syntax = _merged_partition(active, links)
            function = tuple(sorted({p for token in doc if token.pos_ in FUNCTION_POS and not token.ent_type_
                                     and token.dep_ != 'neg' and token.lower_ not in PROTECTED
                                     for p in overlapping(token.idx, token.idx+len(token))}))
        return Prepared(ids, active, eligible, {i: tuple(replacements[i]) for i in active},
                        {i: tuple(replacements[i].values()) for i in active}, lexical,
                        tuple(token_to_word), syntax, function, scope)

    def _draw(self, native, law, candidates, n, rng):
        if law == 'uniform':
            native_index = np.searchsorted(self.ids, native)
            indices = rng.integers(len(self.ids)-1, size=n)
            return self.ids[indices + (indices >= native_index)]
        if law == 'zipf':
            out = self.zipf_ids[np.searchsorted(self.zipf_cdf, rng.random(n))]
            while (matches := (out == native)).any():
                out[matches] = self.zipf_ids[np.searchsorted(self.zipf_cdf, rng.random(matches.sum()))]
            return out
        available = self.mask_ids if law == 'mask' else np.asarray(candidates)
        return rng.choice(available[available != native], size=n, replace=True)

    def banks(self, prepared, donor_law, *, seed, anchors=12, holdout=8, calibration=6, fraction=.30):
        """Return three shape-preserving banks and a JSON-compatible provenance manifest."""
        if donor_law not in DONOR_LAWS or anchors < 2 or min(holdout, calibration) < 1 or not 0 < fraction < 1:
            raise ValueError('Invalid donor bank settings')
        d = len(prepared.active)
        if not d:
            raise ValueError('A donor bank requires an editable position')
        per_row = min(d, max(1, round(d*fraction)))
        # Pattern choices are seeded independently of donor-law candidate draws.
        seeds = np.random.SeedSequence(seed).spawn(4)
        plan_rng, donor_rng = np.random.default_rng(seeds[0]), np.random.default_rng(seeds[3])
        order = plan_rng.permutation(d)
        used_patterns = set()

        def fresh(rng):
            for _ in range(24):
                selected = tuple(sorted(rng.choice(d, size=per_row, replace=False)))
                if selected not in used_patterns:
                    break
            used_patterns.add(selected)
            return selected

        fit = [()]
        for i in range(anchors-1):
            start = i*per_row
            if start < d:
                selected = tuple(sorted(order[np.arange(start, start+per_row) % d]))
                used_patterns.add(selected)
            else:
                selected = fresh(plan_rng)
            fit.append(selected)

        patterns = {'anchors': fit}
        for name, count, phase_seed in zip(('holdout', 'calibration'), (holdout, calibration), seeds[1:3], strict=True):
            rng = np.random.default_rng(phase_seed)
            patterns[name] = [fresh(rng) for _ in range(count)]
        banks = {}
        used_rows = set()
        collisions = {}
        pattern_arrays = {}
        for phase, plan in patterns.items():
            mask = np.zeros((len(plan), d), dtype=bool)
            unique_phase = set()
            rows = np.broadcast_to(prepared.ids, (len(plan), len(prepared.ids))).copy()
            repeated = 0
            cross_phase = 0
            for i, (row, selected) in enumerate(zip(rows, plan, strict=True)):
                mask[i, list(selected)] = True
                positions = [prepared.active[col] for col in selected]
                attempts = 64 if positions else 1
                draws = [self._draw(int(prepared.ids[pos]), donor_law, prepared.candidates[pos], attempts, donor_rng)
                         for pos in positions]
                for values in zip(*draws, strict=True):
                    row[positions] = values
                    if row.tobytes() not in used_rows and row.tobytes() not in unique_phase:
                        break
                key = row.tobytes()
                repeated += key in unique_phase
                cross_phase += key in used_rows
                unique_phase.add(key)
            used_rows.update(unique_phase)
            banks[phase] = rows
            pattern_arrays[phase] = mask
            collisions[phase] = {'unique_rows': len(unique_phase), 'within_phase': repeated, 'cross_phase': cross_phase}
        return banks, {
            'donor_law': donor_law, 'seed': int(seed), 'target_fraction': float(fraction),
            'max_edits_per_row': per_row,
            'active_positions': list(prepared.active), 'eligible_positions': list(prepared.eligible),
            'scope_positions': list(prepared.scope_positions),
            'coherent_alternatives': {str(p): list(prepared.candidate_text[p]) for p in prepared.active},
            'patterns_sha256': {name: sha256(value.tobytes()).hexdigest() for name, value in pattern_arrays.items()},
            'actual_fraction': {name: float(value.mean()) for name, value in pattern_arrays.items()},
            'donor_collisions': collisions,
            'unique_change_patterns': {name: len(set(plan)) for name, plan in patterns.items()},
            'anchor_coverage': np.flatnonzero(pattern_arrays['anchors'].any(axis=0)).size/d,
        }

    def partition(self, prepared, grouping, *, calibrated=None, seed=0):
        active, ids = prepared.active, prepared.ids
        if grouping == 'position':
            return tuple((i,) for i in active)
        if grouping in ('word', 'word_type', 'token_id'):
            indices = [prepared.token_to_word[i] for i in active]
            values = {'word': indices, 'word_type': [prepared.words[i].lower() for i in indices],
                      'token_id': ids[list(active)]}
            return _mapped_groups(active, values[grouping])
        if grouping in ('syntax', 'syntax_fixed', 'function_only'):
            if prepared.syntax is None:
                raise ValueError('Syntax grouping requires a loaded spaCy dependency model')
            if grouping == 'syntax':
                return prepared.syntax
            function = set(prepared.function_positions)
            free = [i for i in active if (i in function) == (grouping == 'function_only')]
            return _mapped_groups(free, [prepared.token_to_word[i] for i in free])
        if grouping in ('frequency', 'frequency_fixed', 'frequency_only'):
            is_frequent = [ids[i] in self.frequent_ids for i in active]
            if grouping == 'frequency':
                return _mapped_groups(active, [-1 if freq else i for i, freq in zip(active, is_frequent, strict=True)])
            free = [i for i, freq in zip(active, is_frequent, strict=True) if freq == (grouping == 'frequency_only')]
            return _mapped_groups(free, [prepared.token_to_word[i] for i in free])
        if grouping in ('agreed', 'agreed_potential', 'agreed_adjacent', 'random_matched'):
            return agreed_partition(active, calibrated, method=grouping, seed=seed)
        raise ValueError(f'Unknown grouping {grouping!r}')

    @staticmethod
    def restrict(prepared, banks, groups):
        """Hold positions outside a conditional partition at the native IDs."""
        retained = {p for group in groups for p in group}
        fixed = sorted(set(prepared.active)-retained)
        if not fixed:
            return banks
        output = {name: rows.copy() for name, rows in banks.items()}
        for rows in output.values():
            rows[:, fixed] = prepared.ids[fixed]
        return output


def calibrate_pairs(calibration_rows, active, evaluate, *, batch_size=32, guard=None):
    """Evaluate unique calibration hybrids in batches, then score position pairs."""
    started = monotonic()
    rows = np.ascontiguousarray(calibration_rows, dtype=np.int64)
    n, length = rows.shape
    active = tuple(active)
    d = len(active)
    points = {}

    def indices(batch):
        return np.fromiter((points.setdefault(row.tobytes(), len(points)) for row in batch), dtype=np.int64)

    def hybrids(positions):
        wide = np.broadcast_to(rows, (n, n, length)).copy()
        wide[:, :, positions] = rows[:, None, positions]
        return indices(wide.reshape(-1, length)).reshape(n, n)

    truth = indices(rows)
    singles = [hybrids([i]) for i in active]
    pairs = {(i,j): hybrids([active[i], active[j]]) for i,j in combinations(range(d), 2)}
    inputs = np.frombuffer(b''.join(points), dtype=np.int64).reshape(-1, length)
    values = []
    for offset in range(0, len(inputs), batch_size):
        if guard is not None:
            guard()
        block = np.asarray(evaluate(inputs[offset:offset+batch_size]), dtype=np.float64)
        values.append(block.reshape(len(block), -1))
    predicted = np.concatenate(values)
    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite pair calibration output')
    base = predicted[truth][None, :, :]
    parts = [predicted[mask] for mask in singles]
    strength = np.zeros((d, d))
    potential = np.zeros_like(strength)
    energy = np.zeros_like(strength)
    for (i,j), mask in pairs.items():
        if guard is not None:
            guard()
        term = predicted[mask]-parts[i]-parts[j]+base
        a, b = term.mean(axis=1), term.mean(axis=0)
        strength[i,j] = strength[j,i] = np.linalg.norm(a, axis=1).mean() + np.linalg.norm(b, axis=1).mean()
        potential[i,j] = potential[j,i] = np.square(a-b).sum(axis=1).mean()
        energy[i,j] = energy[j,i] = np.square(a).sum(axis=1).mean()
    return {'strength': strength.tolist(), 'potential': potential.tolist(), 'energy': energy.tolist(),
            'unique_queries': len(inputs), 'seconds': monotonic()-started}


def agreed_partition(active, calibrated, *, method='agreed', seed=0):
    """Pick a pre-search partition from a calibrated position-pair graph."""
    if calibrated is None:
        raise ValueError('Pair-guided partition requires calibration first')
    active = tuple(active)
    count = len(active)
    if method == 'random_matched':
        sizes = [len(g) for g in agreed_partition(active, calibrated)]
        permuted = np.random.default_rng(seed).permutation(active)
        return tuple(sorted(tuple(sorted(map(int, row))) for row in np.split(permuted, np.cumsum(sizes)[:-1])))
    matrix = np.asarray(calibrated['potential' if method == 'agreed_potential' else 'strength'])
    groups = [(i,) for i in range(count)]
    target = max(2, int(np.ceil(.65*count)))
    threshold = None
    while len(groups) > target:
        candidates = []
        for a,b in combinations(groups, 2):
            if len(a)+len(b)>4:
                continue
            if method == 'agreed_adjacent' and min(abs(active[i]-active[j]) for i in a for j in b)>1:
                continue
            score = matrix[np.ix_(a,b)].mean()/np.sqrt(len(a)*len(b))
            candidates.append((-score,a,b))
        if not candidates:
            break
        neg, a, b = min(candidates)
        score = -neg
        threshold = .05*score if threshold is None else threshold
        if score <= 0 or score < threshold:
            break
        groups = sorted([g for g in groups if g not in (a,b)] + [tuple(sorted(a+b))])
    return tuple(tuple(active[i] for i in group) for group in groups)
