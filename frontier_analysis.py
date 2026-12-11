"""Audit a frozen vector-valued explanation, without calling the language model."""
from itertools import combinations
import numpy as np

from metrics import score_reconstruction


def probes(d, seed, complete=False, count=128):
    """Selectors use little-endian bit i for token position i."""
    rng = np.random.default_rng(seed)
    bits = 1 << np.arange(d)
    def draw(p):
        return (rng.random((count, d)) < p) @ bits
    masks = np.arange(1 << d) if complete else draw(.8)
    weights = None
    if complete:
        degrees = np.fromiter((int(s).bit_count() for s in masks), int)
        weights = .8 ** degrees * .2 ** (d - degrees)
    full = (1 << d) - 1
    shells = {f'edit{k}': np.array([full ^ sum(1 << i for i in u)
              for u in combinations(range(d), k)], dtype=int) for k in (1, 2) if k <= d}
    return {'local': masks, 'validation': draw(.8), 'global': draw(.5),
            'fresh': draw(.8), 'endpoint': np.array([full]), **shells}, weights


def loss(y, pred, weights=None):
    y = np.asarray(y, dtype=np.float64)
    w = np.full(len(y), 1 / len(y)) if weights is None else np.asarray(weights) / np.sum(weights)
    mean = w @ y
    sse = float(w @ np.square(y - pred).sum(axis=1))
    sst = float(w @ np.square(y - mean).sum(axis=1))
    return {'sse': sse, 'sst': sst, 'r2': 1 - sse/sst if sst > 1e-25 else None}


def product_transform(table, d, p=.8):
    """Exact orthonormal coefficients under independent Bernoulli(p) retention."""
    out = np.array(table, dtype=np.float64, copy=True)
    for i in range(d):
        pair = out.reshape(-1, 2, 1 << i, out.shape[-1])
        low, high = pair[:, 0].copy(), pair[:, 1].copy()
        pair[:, 0] = (1-p)*low+p*high
        pair[:, 1] = np.sqrt(p*(1-p))*(high-low)
    return out


def truth_floor(table, d):
    energy = np.square(product_transform(table, d)).sum(axis=1)
    by_order = np.bincount([s.bit_count() for s in range(len(energy))], weights=energy)
    variance = by_order[1:].sum()
    return {str(k): float(by_order[k+1:].sum()/variance) if variance > 1e-25 else None
            for k in range(d+1)}


class Audits:
    """Precompute selector designs only. Gold model responses never enter a fit."""
    def __init__(self, d, masks, y, weights, answer=None, evidence=()):
        self.d, self.masks, self.y, self.weights = d, masks, y, weights
        self.answer, self.evidence = answer or {}, sorted(set(evidence))
        self.sel, self.idx = np.unique(np.concatenate(list(masks.values())), return_inverse=False), {}
        for name, ids in masks.items():
            self.idx[name] = np.searchsorted(self.sel, ids)
        self.design = {}

    def basis(self, kind):
        if kind in self.design:
            return self.design[kind]
        subsets = np.arange(1 << self.d)
        if kind == 'subset':
            values = ((self.sel[:, None] & subsets) == subsets).astype(float)
        elif kind == 'product':
            values = np.ones((len(self.sel), len(subsets)))
            for i in range(self.d):
                cols = (subsets & (1 << i)) != 0
                phi = (((self.sel >> i) & 1)-.8)/.4
                values[:, cols] *= phi[:, None]
        else:
            raise ValueError(f'Unsupported basis {kind}')
        self.design[kind] = values
        return values

    def _compression(self, support, coeff, design, kind):
        degree = np.array([int(s).bit_count() for s in support])
        size = np.linalg.norm(coeff, axis=1)
        if kind == 'subset':
            size *= .8 ** (degree/2)
        ix = np.where(degree > 0)[0]
        ranked = ix[np.lexsort((support[ix], -size[ix]))]
        levels = sorted({0, len(ix), *(1 << i for i in range(len(ix).bit_length()))} & set(range(len(ix)+1)))
        baseline = coeff[degree == 0].sum(axis=0)
        current = np.broadcast_to(baseline, (len(design), len(baseline))).copy()
        rows = []
        prev = 0
        for k in levels:
            ids = ranked[prev:k]
            if len(ids):
                current += design[:, ids] @ coeff[ids]
            rows.append({'terms': k, 'val_r2': loss(self.y['validation'], current[self.idx['validation']])['r2'],
                         'local_r2': loss(self.y['local'], current[self.idx['local']], self.weights)['r2']})
            prev = k
        return rows

    def score(self, support, coeff, kind, *, complete=False, extra=True):
        support, coeff = np.asarray(support, dtype=int), np.asarray(coeff, dtype=np.float64)
        if not len(support) or coeff.ndim != 2 or not np.isfinite(coeff).all():
            raise ValueError('No finite predictor')
        design = self.basis(kind)[:, support]
        pred = design @ coeff
        local = loss(self.y['local'], pred[self.idx['local']], self.weights)
        result = {'local_'+key: value for key, value in local.items()}
        for name in self.idx:
            if name == 'local':
                continue
            e = loss(self.y[name], pred[self.idx[name]])
            result[('val' if name == 'validation' else name)+'_r2'] = e['r2']
            result[name+'_sse'] = e['sse']
        degree = np.array([int(s).bit_count() for s in support])
        norms = np.linalg.norm(coeff, axis=1)
        nonzero = norms > 1e-12
        result.update(terms=int(sum(degree>0)), nonzero_terms=int(sum(nonzero & (degree>0))),
                      terms_by_order=np.bincount(degree, minlength=self.d+1).tolist(),
                      nonzero_by_order=np.bincount(degree[nonzero], minlength=self.d+1).tolist(),
                      compression=self._compression(support, coeff, design, kind))
        if complete:
            # At complete truths self.sel is the whole cube, in mask order.
            orth = product_transform(pred, self.d)
            energy = (orth**2).sum(axis=1)
            result['product_energy_by_order'] = np.bincount([s.bit_count() for s in range(len(orth))],weights=energy).tolist()
            result['common_compression'] = self._compression(np.arange(len(orth)), orth,
                                                             self.basis('product'), 'product')
        if extra:
            # Use a fixed, equally weighted probe bank for legacy metrics, separately
            # from the exact/weighted primary local score. OTHER is excluded from wins.
            ids = self.idx['global']
            decisions = list(range(coeff.shape[1]-1)) if coeff.shape[1]>2 else None
            result['legacy_global'] = score_reconstruction(self.y['global'], pred[ids],
                                      kind='probability', decision_indices=decisions)
            if 'global_correct' in self.answer:
                for flag in (True, False):
                    keep = np.asarray(self.answer['global_correct']) == flag
                    result[f'modified_correct_{int(flag)}'] = dict(n=int(keep.sum()), **(
                        loss(self.y['global'][keep], pred[ids][keep]) if keep.any() else {}))
            if 'hybrid_correct' in self.answer:
                correct, actual = self.answer['hybrid_correct'], self.answer['hybrid_y']
                fitted = np.broadcast_to(pred[ids][:,None,:],actual.shape)
                for flag in (True,False):
                    use = correct==flag
                    result[f'physical_correct_{int(flag)}'] = dict(n=int(use.sum()), **(
                        loss(actual[use],fitted[use]) if use.any() else {}))
            # Split the local RMS weight of each interaction equally among its tokens.
            importance = np.zeros(self.d)
            for s, weight, level in zip(support, norms, degree):
                if not level:
                    continue
                if kind == 'subset':
                    weight *= .8 ** (level/2)
                for i in range(self.d):
                    if int(s) & (1 << i):
                        importance[i] += weight**2 / level
            result['token_importance'] = importance.tolist()
            if 'edit1' in self.y:
                shifts = np.linalg.norm(self.y['edit1']-self.y['endpoint'][0],axis=1)
                winners = importance==importance.max()
                result['highlight_removal_l2'] = float(shifts[winners].mean())
                result['random_removal_l2'] = float(shifts.mean())
            if 0 < len(self.evidence) < self.d:
                from scaling_eval import rank_evidence
                grades = rank_evidence([(i,) for i in range(self.d)], importance,
                                       range(self.d), self.evidence)
                result['evidence_ap'] = grades.get('average_precision')
                result['evidence_equal_budget'] = grades.get('evidence_recall')
        return result
