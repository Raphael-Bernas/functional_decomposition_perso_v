"""Finite-donor scoring for large token games, without allocating the Boolean cube."""
from collections import Counter
from math import comb
from time import monotonic

import numpy as np

from compare_game import DonorGame
from metrics import score_reconstruction


class FitLimit(Exception):
    """No more physical input rows can be spent on this fit."""


class FitExpired(Exception):
    """This fit reached its standalone wall-clock allowance."""


class RowOracle:
    """One cold fit, with batched unique evaluations and an exact replay table."""

    def __init__(self, oracle, batch, limit, guard=lambda: None, target='top128_other', replay=None):
        self.oracle, self.batch, self.limit = oracle, batch, limit
        self.guard, self.target, self.replay = guard, target, replay
        self.table = {}
        self.batches = 0
        self.requests = 0
        if replay is None:
            oracle.cache.clear()
        self.start = oracle.counters()

    def __call__(self, points):
        self.guard()
        points = np.asarray(points, dtype=np.int64)
        self.requests += len(points)
        keys = [row.tobytes() for row in points]
        missing = {key: i for i, key in enumerate(keys) if key not in self.table}
        if len(self.table) + len(missing) > self.limit:
            raise FitLimit(f'physical row budget {self.limit}')
        entries = list(missing)
        for start in range(0, len(entries), self.batch):
            self.guard()
            part = entries[start:start + self.batch]
            if self.replay is None:
                values = self.oracle.evaluate(self.target, points[[missing[k] for k in part]])
            else:
                if any(k not in self.replay for k in part):
                    raise RuntimeError('Replay queried a row absent from the live fit')
                values = [self.replay[k] for k in part]
            self.table.update(zip(part, values, strict=True))
            self.batches += 1
        return np.stack([self.table[k] for k in keys])

    def cost(self, length):
        after = self.oracle.counters()
        rows = after['model_rows'] - self.start['model_rows']
        return dict(model_rows=rows, model_batches=after['model_forwards']-self.start['model_forwards'],
                    model_seconds=after['model_seconds']-self.start['model_seconds'],
                    model_tokens=rows*length, unique_inputs=len(self.table), requested_rows=self.requests)


def bits(masks, dimension):
    return np.asarray([[bool(int(mask) & (1 << i)) for i in range(dimension)]
                       for mask in masks], dtype=bool).reshape(-1, dimension)


def batch_precision(oracle, points, batch_size):
    """Measure the numerical effect of regrouping identical inputs on this device."""
    _, indices = np.unique(points, axis=0, return_index=True)
    sample = points[np.sort(indices)[:batch_size]]
    def evaluate(rows):
        oracle.cache.clear()
        return oracle.evaluate('top128_other', rows)
    try:
        batch = evaluate(sample)
        repeat = evaluate(sample)
        # Bound independent forwards even when production batches are very large.
        n = min(len(sample), 4)
        solo = np.concatenate([evaluate(row[None, :]) for row in sample[:n]])
        difference = solo.astype(np.float64) - batch[:n]
        return dict(batch_rows=len(sample), singleton_rows=n,
                    max_abs_probability_delta=float(np.abs(difference).max()),
                    rms_probability_delta=float(np.sqrt(np.square(difference).mean())),
                    repeat_batch_max_abs_delta=float(np.max(np.abs(batch-repeat))),
                    winner_disagreements=int(np.sum(solo[:,:128].argmax(1)!=batch[:n,:128].argmax(1))))
    finally:
        oracle.cache.clear()


def probes(dimension, count, seed):
    """Uniform distinct proper coalitions, in portable arbitrary-width integers."""
    full = (1 << dimension) - 1
    if full - 1 <= count:
        return list(range(1, full))
    import random
    rng = random.Random(seed)
    selected = set()
    while len(selected) < count:
        mask = rng.getrandbits(dimension)
        if 0 < mask < full:
            selected.add(mask)
    return sorted(selected)


def score_rows(truth, predicted):
    if not truth.size:
        return {}
    truth, predicted = truth.reshape(-1, 129), predicted.reshape(-1, 129)
    stats = score_reconstruction(truth, predicted, kind='probability', decision_indices=range(128))
    if np.all(truth == truth[0]):
        stats['r2'] = None
    return stats


def original_prompt_scores(truth_a, truth_b, predicted):
    """Recipient zero is the intact prompt. The last selector keeps every group."""
    return dict(original_fit=score_rows(truth_a[:-1, :1], predicted[:-1, :1]),
                original_fresh=score_rows(truth_b[:-1, :1], predicted[:-1, :1]),
                original_endpoint=score_rows(truth_b[-1:, :1], predicted[-1:, :1]))


def evaluate_prediction(truth_a, truth_b, predicted, correct):
    # The last mask is the intact recipient. Row zero is the original prompt.
    result = dict(fit=score_rows(truth_a[:-1,1:], predicted[:-1,1:]),
                  fresh=score_rows(truth_b[:-1,1:], predicted[:-1,1:]),
                  endpoint=score_rows(truth_b[-1:,1:], predicted[-1:,1:]))
    result.update(original_prompt_scores(truth_a, truth_b, predicted))
    for flag in (False, True):
        selected = np.flatnonzero(np.asarray(correct[1:]) == flag) + 1
        result['edited_correct' if flag else 'edited_wrong'] = dict(
            recipients=len(selected), scores=score_rows(truth_b[:-1,selected], predicted[:-1,selected]))
    return result


def rank_evidence(groups, scores, all_positions, evidence):
    """Score only annotated cases. Ties share an AP threshold, and the budget fractionally."""
    if not evidence or not len(groups):
        return {}
    positions = list(all_positions)
    gold = np.isin(positions, list(evidence))
    if not np.any(gold):
        return {}
    weights = {p: float(score)/len(group) for group, score in zip(groups, scores, strict=True)
               for p in group}
    vals = np.array([weights.get(p, 0.) for p in positions])
    if not np.isfinite(vals).all():
        return {}
    total = int(gold.sum())
    selected = relevant = recovered = 0.
    ap = 0.
    for value in np.unique(vals)[::-1]:
        subset = vals == value
        n, hits = subset.sum(), gold[subset].sum()
        recovered += min(n, max(0, total-selected)) * hits/n
        selected += n
        relevant += hits
        ap += hits/total * relevant/selected
    return dict(average_precision=ap, evidence_recall=recovered/total, evidence_tokens=total,
                passage_tokens=len(positions), evidence_prevalence=total/len(positions))


def audit_explanation(game, groups, scores, seed, *, controls=12):
    """Remove strongest ranked group versus size-matched random *tokens* from eligible positions."""
    import random
    if not len(groups) or not np.isfinite(scores).all() or np.ptp(scores) == 0:
        return {}
    rng = random.Random(seed)
    index = int(np.argmax(scores))
    positions = sorted({p for group in groups for p in group})
    top = sorted(groups[index])
    # Reuse the same donor game, allowing individual token removals in the controls.
    base = DonorGame(game.anchors, game.recipients[:1], [(p,) for p in positions], game.evaluate)
    indices = {p:i for i,p in enumerate(positions)}
    removal = {tuple(top)}
    total = comb(len(positions),len(top))
    while len(removal) < min(controls+1, total):
        removal.add(tuple(sorted(rng.sample(positions, len(top)))))
    sets = [[], top] + [list(s) for s in sorted(removal) if list(s)!=top]
    masks = np.ones((len(sets),len(positions)),dtype=bool)
    for i, items in enumerate(sets):
        masks[i,[indices[p] for p in items]] = False
    values = base(masks)[:,0,0]
    changes = np.abs(values[0]-values[1:])
    return dict(highlight_positions=top, removal_delta=float(changes[0]),
                random_removal_delta=float(changes[1:].mean()) if len(changes)>1 else None,
                random_controls=len(changes)-1)


def matched_sobol(game, d, samples, seed, wheel):
    """Use upstream Interpreto indices on a streamed native-recipient donor game."""
    import torch
    from scipy.stats import qmc
    from compare_interpreto import _load_estimator
    begin = monotonic()
    module = _load_estimator(wheel)
    u = qmc.Sobol(2*d, scramble=True, seed=seed).random_base2(samples.bit_length()-1)
    a, b = np.split(u.astype(np.float32)<.5, 2, axis=1)
    scalar_game = DonorGame(game.anchors, game.recipients[:1], game.groups, game.evaluate)
    def channel(x):
        return scalar_game(x)[:,0,0]
    values = [channel(a),channel(b)]
    for i in range(d):
        ab = a.copy()
        ab[:,i] = b[:,i]
        values.append(channel(ab))
    y = torch.from_numpy(np.concatenate(values)[:,None])
    result = {}
    if torch.var(y) == 0:
        return dict(status='constant_game', design_rows=(d+2)*samples)
    for kind in ('first','total'):
        estimator = module.SobolAggregator(samples, getattr(module.SobolIndicesOrders,kind.upper()+'_ORDER'))
        result[kind] = estimator.aggregate(y, torch.empty(0))[0].tolist()
    if not np.isfinite(result['total']+result['first']).all():
        return dict(status='undefined_indices', design_rows=(d+2)*samples)
    return dict(status='ok', **result, group_scores=result['total'], design_rows=(d+2)*samples,
                runtime_seconds=monotonic()-begin, samples=samples)


def audit_span(game, groups, scores, seed, *, max_width=3, controls=12):
    """Compare the best contiguous eligible token window with random equal-length windows."""
    import random
    weights = {p: float(score)/len(group) for group, score in zip(groups,scores,strict=True) for p in group}
    positions = sorted(weights)
    if not positions:
        return {}
    for width in range(min(max_width,len(positions)),0,-1):
        windows = [positions[i:i+width] for i in range(len(positions)-width+1)
                   if positions[i+width-1]-positions[i]==width-1]
        if len(windows)>=2:
            break
    if len(windows)<2:
        return {}
    strength = np.array([sum(weights[p] for p in window) for window in windows])
    if not np.isfinite(strength).all() or np.ptp(strength)==0:
        return {}
    best = int(strength.argmax())
    other = random.Random(seed).sample([i for i in range(len(windows)) if i!=best],
                                       min(controls,len(windows)-1))
    selections = [[], windows[best]] + [windows[i] for i in other]
    masks = np.ones((len(selections),len(positions)),dtype=bool)
    by_position={p:i for i,p in enumerate(positions)}
    for i,window in enumerate(selections):
        masks[i,[by_position[p] for p in window]]=False
    values=DonorGame(game.anchors,game.recipients[:1],[(p,) for p in positions],game.evaluate)(masks)[:,0,0]
    changes=np.abs(values[0]-values[1:])
    return dict(highlight_positions=windows[best], removal_delta=float(changes[0]),
                random_removal_delta=float(changes[1:].mean()), random_controls=len(other), width=width)


def hybrid_audit(anchors, recipients, groups, selectors, evaluate, batch):
    """Preserve each real donor hybrid's output and answer, before averaging."""
    vectors, raw_choices = [], []
    for mask in selectors:
        cols = [pos for i in np.flatnonzero(mask) for pos in groups[i]]
        hybrids = np.broadcast_to(anchors,(len(recipients),*anchors.shape)).copy()
        hybrids[:,:,cols] = recipients[:,None,cols]
        unique, inv = np.unique(hybrids.reshape(-1,hybrids.shape[-1]),axis=0,return_inverse=True)
        predictions, choices = [], []
        for off in range(0,len(unique),batch):
            part=unique[off:off+batch]
            predictions.append(evaluate('top128_other',part))
            choices.append(evaluate('choice_raw_probability',part))
        shape=hybrids.shape[:2]
        vectors.append(np.concatenate(predictions)[inv.ravel()].reshape(*shape,-1))
        raw_choices.append(np.concatenate(choices)[inv.ravel()].reshape(*shape,-1))
    return np.stack(vectors), np.stack(raw_choices)


def hybrid_scores(individual, choices, prediction, gold):
    """The predictor targets a donor mean; this additional metric includes donor variation."""
    y = individual[:-1,1:,:,:]
    q = np.broadcast_to(prediction[:-1,1:,None,:], y.shape)
    correct = choices[:-1,1:,:,:].argmax(axis=-1)==gold
    return {key:dict(count=int(mask.sum()),scores=score_rows(y[mask],q[mask]))
            for key,mask in [('correct',correct),('wrong',~correct)]}
