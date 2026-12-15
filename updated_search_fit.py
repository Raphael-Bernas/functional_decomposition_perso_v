"""Price and independently score the two updated searches on a frozen deletion grid."""
from time import perf_counter

import numpy as np

from deletion_core.fit import local_r2
from deletion_extended_fit import budgets_for
from deletion_report import _nonzero, mobius
from updated_search_engine import search_path


def reconstruct(support, coefficients, intact, size, reverse):
    """Sum coefficients over retained (or deleted) subsets for the external audit."""
    if len(support) == 0:
        return np.broadcast_to(intact, (size, len(intact)))
    out = np.zeros((size, len(intact)), dtype=np.float64)
    out[support] = coefficients
    for bit in range(size.bit_length() - 1):
        block = out.reshape(-1, 2, 1 << bit, len(intact))
        block[:, 1] += block[:, 0]
    return out[::-1] if reverse else out


def price_and_score(y, ids, val, path, case, replicate, label, budgets):
    full = len(y) - 1
    d = full.bit_length()
    order = np.array([m.bit_count() for m in range(len(y))])
    weights = {p: p**order * (1.-p)**(d-order) for p in (.5, .65, .8, .9)}
    wval = np.full(len(val), 1 / len(val))
    valid_ids = np.unique(ids[val])
    cost = len(valid_ids) + np.r_[0, np.cumsum(~np.isin(path.paid_ids, valid_ids))]
    fits, native = [], []
    for orientation in ('centered', 'original'):
        reverse = orientation == 'centered'
        coef = getattr(path, orientation)
        # Independent check on the entire finite game, outside acquisition and selection.
        np.testing.assert_allclose(coef, mobius(y[::-1] if reverse else y)[path.support],
                                   rtol=2e-8, atol=1e-10)
        variables = full-val if reverse else val
        valid_pred = np.zeros((len(val), y.shape[1]), dtype=np.float64)
        base = dict(case=case, replicate=replicate, d=d, method=f'{label}_{orientation}')
        fallback = np.broadcast_to(y[-1], valid_pred.shape)
        candidates = [dict(n=0, order=0, total=1, val=local_r2(y[val], fallback, wval))]
        prev = highest = 0
        for cp in path.checkpoints:
            for i in range(prev, cp.n_terms):
                u = int(path.support[i])
                valid_pred[(variables & u) == u] += coef[i]
                highest = max(highest, u.bit_count())
            candidates.append(dict(n=cp.n_terms, order=highest, total=int(cost[cp.fit_queries]),
                                   val=local_r2(y[val], valid_pred, wval)))
            prev = cp.n_terms

        scores = {}

        def audit(n):
            if n not in scores:
                pred = reconstruct(path.support[:n], coef[:n], y[-1], len(y), reverse)
                count = len(_nonzero(np.linalg.norm(coef[:n], axis=1))) if n else 0
                scores[n] = dict(nonzero=count, audit_r2=local_r2(y, pred, weights[.8]),
                                 uniform_r2=local_r2(y, pred, weights[.5]),
                                 audit_r2_p65=local_r2(y, pred, weights[.65]),
                                 audit_r2_p90=local_r2(y, pred, weights[.9]),
                                 local_tv=.5 * float(weights[.8] @ abs(y-pred).sum(axis=1)))
            return scores[n]

        for cap in budgets:
            affordable = [c for c in candidates if c['total'] <= cap]
            best = max(c['val'] for c in affordable)
            selected = min((c for c in affordable if c['val'] >= best-1e-8),
                           key=lambda c: (c['order'], max(0, c['n']-1), c['total'], -c['val']))
            charge = max(c['total'] for c in affordable)
            info = audit(selected['n'])
            fits.append(dict(**base, budget=cap, budget_fraction=cap/len(y), queries=charge,
                             selected_queries=selected['total'], order=selected['order'],
                             selected_components=max(0, selected['n']-1),
                             validation_r2=selected['val'],
                             terms_per_evaluation=info['nonzero']/charge, **info))

        for epsilon in (.10, .05, .01):
            cp = next((c for c in path.checkpoints if c.loss <= epsilon*c.variance),
                      path.checkpoints[-1])
            k = cp.n_terms
            native.append(dict(**base, epsilon=epsilon, reached=cp.loss <= epsilon*cp.variance,
                               fit_queries=cp.fit_queries, n_terms=k-1, computed=cp.computed,
                               reached_order=max(int(x).bit_count() for x in path.support[:k]),
                               anchor_r2=(1-cp.loss/cp.variance) if cp.variance else None, **audit(k)))
    return fits, native


def fit_seed(y, physical_ids, anchor_masks, val, case, replicate):
    """Use the archived anchors, validation draws, identities and both historical readouts."""
    y = np.asarray(y, dtype=np.float64)
    physical_ids = np.asarray(physical_ids, dtype=int)
    val = np.asarray(val, dtype=int)
    budgets = budgets_for((len(y)-1).bit_length())
    fits, native, traces = [], [], {}
    for label, variant in [('parent', 'adaptive_new'), ('vin', 'adaptive_vin')]:
        start = perf_counter()
        path = search_path(y, physical_ids, anchor_masks, variant)
        solver_seconds = perf_counter() - start
        rows, stops = price_and_score(y, physical_ids, val, path, case, replicate, label, budgets)
        fits.extend(rows)
        native.extend(stops)
        traces[label] = dict(support=path.support.tolist(), paid_ids=path.paid_ids.tolist(),
                             checkpoints=[vars(c) for c in path.checkpoints],
                             logical_rows=path.logical_rows, status=path.status,
                             solver_seconds=solver_seconds, search_and_audit_seconds=perf_counter()-start)
    return fits, native, traces
