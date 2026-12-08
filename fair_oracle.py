"""Exact model-input reuse and a checked model batch protocol."""
from collections import OrderedDict
from math import inf

import numpy as np

from compare_game import DonorGame
from scaling_eval import RowOracle


def _pad(rows, size):
    rows = np.asarray(rows)
    if not size or len(rows) == size:
        return rows
    if not 0 < len(rows) <= size:
        raise ValueError('A physical forward must hold at most one batch')
    return np.concatenate((rows, np.repeat(rows[-1:], size - len(rows), axis=0)))


def _top128(logits, top):
    import torch

    log_z = logits.logsumexp(-1, keepdim=True)
    selected = (logits.index_select(1, top) - log_z).exp()[:, :128]
    remainder = (1 - selected.sum(-1, keepdim=True)).clamp_min(0)
    result = torch.cat((selected, remainder), dim=1).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite top-128 probabilities')
    return result


class _DirectTarget:
    """Use one measured vector per row, with the method owning its sole cache."""

    def __init__(self, oracle, size):
        self.oracle = oracle
        self.cache = oracle.cache
        self.size = size

    def counters(self):
        return self.oracle.counters()

    def evaluate(self, target, rows):
        logits = self.oracle.model.logits(_pad(rows, self.size))
        if target == 'top128_other':
            return _top128(logits, self.oracle.top)[:len(rows)]
        views, full = self.oracle._views(logits, target == 'full_probability')
        return (full if target == 'full_probability' else views[target])[:len(rows)]


class _FixedPrompt:
    """Shared audit/grouping views under the same batch convention as fitting."""

    def __init__(self, prompt, batch):
        self.prompt = prompt
        self.batch = batch
        self.cache = OrderedDict()
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.prompt, name)

    def counters(self):
        return self.prompt.counters() | {'cache_hits': self.hits}

    def evaluate(self, target, rows):
        if target == 'full_probability':
            raise ValueError('The fair study selects top-128 plus OTHER and answer diagnostics')
        rows = np.asarray(rows)
        keys = [self.prompt.key(row) for row in rows]
        found = {}
        for key in keys:
            if key in self.cache:
                found[key] = self.cache[key]
                self.cache.move_to_end(key)
                self.hits += 1
        missing = {key: index for index, key in enumerate(keys) if key not in found}
        entries = list(missing)
        for start in range(0, len(entries), self.batch):
            part = entries[start:start+self.batch]
            logits = self.model.logits(_pad(rows[[missing[k] for k in part]], self.batch))
            views, _ = self.prompt._views(logits, False)
            for i, key in enumerate(part):
                result = {name: value[i].copy() for name, value in views.items()}
                found[key] = self.cache[key] = result
            while len(self.cache) > self.prompt.cache_entries:
                self.cache.popitem(last=False)
        return np.stack([found[k][target] for k in keys])


def fixed_prompt_oracle(oracle, batch):
    """Score all independent truth and answer diagnostics with fixed forward shape.

    The intact prompt defines the frozen token IDs on its initial singleton
    forward. As in the original protocol, `native` describes that selection;
    `evaluate` on the intact row supplies probabilities under the new protocol.
    """
    if batch < 1:
        raise ValueError('Batch size must be positive')
    return _FixedPrompt(oracle, batch)


def choose_batch_protocol(oracle, points, requested_batch):
    """Verify exact reproducibility and packed-reference parity for this device.

    The mixed-batch test includes duplicates, reorderings, each tested row in
    every slot, and a repeated forward. Unsuccessful batch sizes are halved
    until a repeatable fixed shape is found, down to a single input.
    """
    import torch

    if requested_batch < 1:
        raise ValueError('Requested batch size must be positive')
    points = np.asarray(points, dtype=np.int64)
    if points.ndim != 2 or not all(points.shape):
        raise ValueError('Supply one or more full token sequences')
    if isinstance(oracle, _FixedPrompt):
        oracle = oracle.prompt
    _, first = np.unique(points, axis=0, return_index=True)
    sample = points[np.sort(first)[:4]]

    def read(raw):
        logits = oracle.model.logits(raw)
        fast = _top128(logits, oracle.top)
        reference = oracle._views(logits, False)[0]['top128_other']
        if not np.array_equal(fast, reference):
            raise RuntimeError('Optimized top-128 projection differs from the reference')
        return logits.detach().cpu().numpy(), fast

    def difference(left, right):
        return float(np.max(np.abs(left - right)))

    def check(size):
        meter = getattr(oracle.model, 'counters', None)
        before = meter() if meter else {}
        stats = dict(batch_size=size, samples=len(sample), reference_top128_equal=True,
                     repeat_logit_delta=0., repeat_probability_delta=0.,
                     slot_logit_delta=0., slot_probability_delta=0.,
                     padding_logit_delta=0., padding_probability_delta=0.)
        # Test singleton repeatability for every representative and alternate
        # compositions across the candidate batch when it holds fewer than four.
        for start in range(0, len(sample), size):
            part = sample[start:start+size]
            base = _pad(part, size)
            logits, prob = read(base)
            second, repeated = read(base)
            stats['repeat_logit_delta'] = max(stats['repeat_logit_delta'], difference(logits, second))
            stats['repeat_probability_delta'] = max(stats['repeat_probability_delta'], difference(prob, repeated))
            if size > 1:
                rotate = np.roll(np.arange(size), 1)
                other, p = read(base[rotate])
                stats['slot_logit_delta'] = max(stats['slot_logit_delta'], difference(other, logits[rotate]))
                stats['slot_probability_delta'] = max(stats['slot_probability_delta'], difference(p, prob[rotate]))
                for i, row in enumerate(part):
                    other, p = read(np.repeat(row[None], size, axis=0))
                    stats['padding_logit_delta'] = max(stats['padding_logit_delta'], difference(other, logits[i:i+1]))
                    stats['padding_probability_delta'] = max(stats['padding_probability_delta'], difference(p, prob[i:i+1]))
        stats['passed'] = all(v == 0 for k, v in stats.items() if k.endswith('_delta'))
        if meter:
            after = meter()
            rows = after['model_rows'] - before['model_rows']
            seconds = after['model_seconds'] - before['model_seconds']
            stats.update(physical_rows=rows, model_seconds=seconds,
                         seconds_per_row=seconds / rows if rows else None)
        return stats

    checks = []
    size = requested_batch
    while True:
        try:
            candidate = check(size)
        except (MemoryError, RuntimeError) as error:
            exhausted = isinstance(error, (MemoryError, torch.OutOfMemoryError)) or 'out of memory' in str(error).lower()
            if size == 1 or not exhausted:
                raise
            candidate = dict(batch_size=size, passed=False, reason=str(error))
        checks.append(candidate)
        if candidate['passed']:
            break
        if size == 1:
            raise RuntimeError(f'Singleton model responses are not reproducible: {candidate}')
        size = max(1, size // 2)
    # This measures compatibility with historical singleton scoring; a nonzero
    # value can arise even when each fixed-batch protocol is itself repeatable.
    _, singleton = read(sample[:1])
    _, padded = read(np.repeat(sample[:1], size, axis=0)) if size > 1 else (None, singleton)
    return dict(batch_size=size, requested_batch=requested_batch,
                mode='fixed_padded' if size > 1 else 'single_row',
                checks=checks, singleton_delta=difference(padded[:1], singleton),
                samples_checked=len(sample), sequence_length=points.shape[1])


class FairRowOracle(RowOracle):
    """One cold cache per fit, preserving the original physical batch schedule.

    Real model calls use the same logits, normalizer, selection and reduction
    as PromptOracle. The underlying RowOracle already stores every unique
    sequence and the vector it returned, so a second per-prompt cache is
    redundant on this path. Replay retains the full raw-token key format.
    """

    def __init__(self, oracle, batch, limit=None, guard=lambda: None,
                 target='top128_other', replay=None, *, fixed_batch=False):
        if batch < 1:
            raise ValueError('Batch size must be positive')
        if isinstance(oracle, _FixedPrompt):
            if oracle.batch != batch:
                raise ValueError('Truth and fit require identical fixed shapes')
            fixed_batch = True
            oracle = oracle.prompt
        if (target == 'top128_other' or fixed_batch) and replay is None and hasattr(oracle, 'model'):
            from model import PromptOracle

            if type(oracle) is PromptOracle:
                oracle = _DirectTarget(oracle, batch if fixed_batch else None)
            elif fixed_batch:
                raise TypeError('Checked fixed batching requires a PromptOracle')
        elif fixed_batch and replay is None:
            raise TypeError('Checked fixed batching requires a PromptOracle')
        self.fixed_batch = bool(fixed_batch)
        super().__init__(oracle, batch, inf if limit is None else limit, guard, target, replay)

    def cost(self, length):
        counts = super().cost(length)
        after = self.oracle.counters()
        if 'model_tokens' in after:
            counts['model_tokens'] = after['model_tokens'] - self.start['model_tokens']
        counts['padding_rows'] = (counts['model_rows'] - len(self.table)
                                  if self.fixed_batch and self.replay is None else 0)
        return counts


class FairDonorGame(DonorGame):
    """Make the same sorted batches as DonorGame using only varying columns.

    Each physical token value is encoded by its rank in the sorted set of
    observed values. Equal-width big-endian rank strings sort exactly like
    integer rows and use fewer bytes in the hybrid construction. The original
    raw tokens (including immutable columns) are restored before inference.
    """

    def _prepare(self):
        # Build ranks at the first timed game call so every fitting method
        # pays for its input packing, even if it constructs the game earlier.
        anchors, recipients, groups = self.anchors, self.recipients, self.groups
        rows = np.concatenate((anchors, recipients))
        self.template = rows[0]
        self.varying = np.flatnonzero(np.any(rows != self.template, axis=0))
        self.tokens = np.unique(rows[:, self.varying])
        self.rank_dtype = np.dtype('u1' if len(self.tokens) <= 256 else
                                   '>u2' if len(self.tokens) <= 65536 else '>u4')
        self.donor_ranks = self._encode(anchors)
        self.recipient_ranks = self._encode(recipients)
        # A sentinel mask column is always false, for positions varying among
        # donors but excluded from the named feature groups.
        membership = np.full(len(self.template), len(groups), dtype=int)
        self.overlap = False
        for i, group in enumerate(groups):
            if np.any(membership[list(group)] != len(groups)):
                self.overlap = True
            membership[list(group)] = i
        self.membership = membership[self.varying]

    def _encode(self, rows):
        return np.searchsorted(self.tokens, rows[:, self.varying]).astype(self.rank_dtype)

    def __call__(self, bits):
        if not hasattr(self, 'membership'):
            self._prepare()
        if self.overlap:
            return super().__call__(bits)
        bits = np.asarray(bits, dtype=bool)
        if bits.ndim != 2 or bits.shape[1] != len(self.groups) or not len(bits):
            raise ValueError('Expected nonempty selectors with one column per group')
        packed = np.packbits(bits, axis=1, bitorder='little')
        self.queried.update(int.from_bytes(row.tobytes(), 'little') for row in packed)
        values = []
        for start in range(0, len(bits), 8):
            part = bits[start:start + 8]
            shape = (len(part), len(self.recipients), len(self.anchors))
            if len(self.varying):
                which = np.pad(part, ((0, 0), (0, 1)))[:, self.membership]
                ranks = np.where(which[:, None, None, :],
                                 self.recipient_ranks[None, :, None, :],
                                 self.donor_ranks[None, None, :, :])
                flat = np.ascontiguousarray(ranks.reshape(-1, len(self.varying)), dtype=self.rank_dtype)
                keys = flat.view(np.dtype((np.void, flat.strides[0]))).ravel()
                _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
                unique = np.broadcast_to(self.template, (len(first), len(self.template))).copy()
                unique[:, self.varying] = self.tokens[flat[first]]
            else:
                unique = self.template[None, :]
                inverse = np.zeros(np.prod(shape), dtype=int)
            outputs = self.evaluate(unique)
            values.append(outputs[inverse.ravel()].reshape(*shape, -1).mean(axis=2, dtype=np.float64))
        return np.concatenate(values)
