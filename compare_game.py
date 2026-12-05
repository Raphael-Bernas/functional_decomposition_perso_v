"""Matched empirical donor games for the top-128 token interaction benchmark."""

from math import comb
from time import perf_counter

import numpy as np

from compare_sobol import sobol_coefficients, sobol_indices, sobol_predict
from lattice import run_search, submasks
from metrics import score_reconstruction


METHODS = ('lattice', 'shapiq_ksii', 'shapiq_fsii', 'sobol', 'shapiq_fsii_sampled',
           'shapiq_kernel', 'shapiq_svarm')
EXACT_INDEX = {'shapiq_ksii': 'shapiq_ksii', 'shapiq_fsii': 'shapiq_fsii',
               'shapiq_fsii_sampled': 'shapiq_fsii', 'shapiq_kernel': 'shapiq_ksii',
               'shapiq_svarm': 'shapiq_ksii'}


def attach_index_errors(rows):
    """Compare native winning-token coefficients to their matching exact Shapley index."""
    indexed = {(r['method'], r['order']): r for r in rows if r.get('status') == 'ok'}
    for (method, order), row in indexed.items():
        reference = indexed.get((EXACT_INDEX.get(method), order))
        if reference is None or 'local_terms' not in row or 'local_terms' not in reference:
            continue
        exact = {tuple(t['groups']): t['value'] for t in reference['local_terms']}
        approximate = {tuple(t['groups']): t['value'] for t in row['local_terms']}
        if exact and exact.keys() == approximate.keys():
            residual = np.array([approximate[mask] - value for mask, value in exact.items()])
            row.update(index_rmse=float(np.sqrt(np.mean(residual**2))),
                       index_mae=float(np.mean(np.abs(residual))))


def selector_bits(masks, d):
    return (np.asarray(masks, dtype=int)[:, None] & (1 << np.arange(d))) != 0


class DonorGame:
    """Return [coalition, recipient, channel] values on a fixed empirical background."""

    def __init__(self, anchors, recipients, groups, evaluate):
        self.anchors = anchors
        self.recipients = recipients
        self.groups = groups
        self.evaluate = evaluate
        self.queried = set()

    def __call__(self, bits):
        values = []
        for start in range(0, len(bits), 8):
            part = bits[start:start + 8]
            hybrid = np.broadcast_to(self.anchors, (len(part), len(self.recipients), *self.anchors.shape)).copy()
            for index, coalition in enumerate(part):
                mask = sum(1 << j for j in np.flatnonzero(coalition).tolist())
                self.queried.add(mask)
                positions = [p for j, group in enumerate(self.groups) if coalition[j] for p in group]
                # Index the final axis after selecting the coalition to preserve axis order.
                hybrid[index][:, :, positions] = self.recipients[:, None, positions]
            unique, inverse = np.unique(hybrid.reshape(-1, hybrid.shape[-1]), axis=0, return_inverse=True)
            out = self.evaluate(unique)
            values.append(out[inverse.ravel()].reshape(*hybrid.shape[:-1], -1).mean(axis=2, dtype=np.float64))
        return np.concatenate(values)


def lottery(d, rng):
    full = (1 << d) - 1
    options = np.arange(1, full)
    return np.sort(rng.choice(options, size=min(len(options), 24), replace=False)).astype(int)


def score(truth, predicted):
    if not truth.size:
        return {}
    actual = truth.reshape(-1,129)
    stats = score_reconstruction(actual, predicted.reshape(-1, 129),
                                 kind='probability', decision_indices=range(128))
    # A mean of identical floating point values can differ from the input by an ulp.
    if np.all(actual == actual[0]):
        stats['r2'] = None
    return stats


def interior_score(truth, predicted, masks, d):
    result = score(truth, predicted)
    if result:
        sizes = [int(m).bit_count() for m in masks]
        weights = [1/(comb(d, s)*s*(d-s)) for s in sizes]
        squared = np.square(truth-predicted).mean(axis=(1,2))
        result['shapley_weighted_rmse'] = float(np.sqrt(np.average(squared,weights=weights)))
        # Variation caused by changing the included groups within each recipient sentence.
        centered = truth - truth.mean(axis=0,keepdims=True)
        within_ss = np.square(centered).sum()
        varying = within_ss > 0 and np.any(truth != truth[:1])
        result['within_recipient_r2'] = float(1 - np.square(truth-predicted).sum()/within_ss) if varying else None
    return result


def sampled_budget(d, order):
    """Common budget for the sampled methods, with headroom for both regressions."""
    columns = sum(comb(d, j) for j in range(order+1))
    budget = max((1 << d)//2, columns+4)
    if 2 <= order <= d//2:
        # KernelSHAP-IQ first spends many coalition rows on the symmetric boundary.
        boundary = 2 * sum(comb(d,j) for j in range(order))
        extra_columns = comb(d,order) - comb(d,order-1)
        budget = max(budget, boundary + 2*extra_columns + 4)
    return min((1 << d)-1, budget)


def factorial_audit(native_cube, support, coefficients, strongest, method):
    """Signed local factorial contrast in probability units, with the complement intact.

    Alternating differences are scaled by 2**(-|U|). A subset-sum coefficient
    on a superset of U contributes that fraction, while a Walsh coefficient
    contributes its full value under the 2b-1 convention. At numerical zero
    (1e-10 probability), the direction of a contrast is left undefined.
    """
    order = truth = predicted = error = agrees = None
    if strongest:
        order = strongest.bit_count()
        scale = 2 ** order
        outside = (len(native_cube) - 1) ^ strongest
        truth = float(sum((-1) ** (order - t.bit_count()) * native_cube[outside | t]
                          for t in submasks(strongest)) / scale)
        supersets = (support & strongest) == strongest
        predicted = float(coefficients[supersets].sum())
        if method != 'sobol':
            predicted /= scale
        error = abs(predicted - truth)
        if min(abs(truth), abs(predicted)) > 1e-10:
            agrees = float(np.sign(truth) == np.sign(predicted))
    return dict(strongest_order=order, strongest_contrast_truth=truth,
                strongest_contrast_pred=predicted, strongest_contrast_abs_error=error,
                strongest_contrast_sign_agreement=agrees)


def fit_method(method, order, game, probe_masks, search, seed, coalition_budget=None):
    """Time one independent order fit. Truth gathering and diagnostics run outside this interval."""
    from compare_shap import fit_shapiq

    d = len(game.groups)
    n = 1 << d
    all_masks = np.arange(n)
    test = np.append(probe_masks, n-1)
    info = {}
    start = perf_counter()
    if method == 'lattice':
        result = search(order)
        support = np.array(sorted(result['support'], key=lambda m: (m.bit_count(), m)))
        values = game(selector_bits(support, d))
        lut = {}
        for j, mask in enumerate(support.tolist()):
            for subset in submasks(mask, proper=True):
                values[j] -= values[lut[subset]]
            lut[mask] = j
        info = {k:result[k] for k in ('status','computed_nodes','expanded_nodes','search_seconds')}
    elif method == 'sobol':
        coefficients = sobol_coefficients(game(selector_bits(all_masks, d)))
        keep = np.array([int(m).bit_count() <= order for m in all_masks])
        support, values = all_masks[keep], coefficients[keep]
    else:
        sampled = method in ('shapiq_fsii_sampled', 'shapiq_kernel', 'shapiq_svarm')
        budget = min(n,coalition_budget) if coalition_budget else max(2,sampled_budget(d,order))
        backend = 'shapiq_fsii' if method == 'shapiq_fsii_sampled' else method
        support, values, info = fit_shapiq(backend, d, order, game,
                                           budget=budget if sampled else n, seed=seed)
        support = np.asarray(support, dtype=int)
    fit_seconds = perf_counter() - start
    if method == 'sobol':
        predicted = sobol_predict(coefficients, test, order)
    else:
        inclusion = (test[:, None] & support) == support
        predicted = (inclusion @ values.reshape(len(support), -1)).reshape(len(test), *values.shape[1:])
    runtime = perf_counter() - start
    if method == 'sobol':
        info = {}
        for label, local in [('vector',coefficients[:,0,:]),('focus_token',coefficients[:,0,0])]:
            effects = sobol_indices(local)
            info[label] = {key:arr.tolist() if effects['variance'] else None
                           for key,arr in effects.items() if key != 'variance'}
            info[label]['variance'] = effects['variance']
    return support, values, predicted, dict(runtime_seconds=runtime, fit_seconds=fit_seconds,
        predict_seconds=runtime-fit_seconds, backend=info, coalitions_requested=len(game.queried),
        probe_masks_queried=len(game.queried.intersection(probe_masks.tolist())))


def evaluate_condition(anchors, recipients, audit_anchors, groups, make_evaluator,
                       timing_mode, batch_size, seed, checkpoint=None, completed=None,
                       coalition_budget=None):
    """Call make_evaluator(cold) to obtain a batching oracle and its local counter reader."""
    from compare_shap import UnidentifiableDesign

    d = len(groups)
    rng = np.random.default_rng(seed)
    full = (1 << d) - 1
    masks = lottery(d, rng)
    test = np.append(masks, full)
    bits = selector_bits(test, d)
    evaluate, audit_cost = make_evaluator(True)
    truth_start = perf_counter()
    same = DonorGame(anchors, recipients, groups, evaluate)(bits)
    fresh_game = DonorGame(audit_anchors, recipients, groups, evaluate)
    fresh = fresh_game(bits)
    native_audit = DonorGame(audit_anchors, recipients[:1], groups, evaluate)(
        selector_bits(np.arange(full+1), d))[:, 0, 0]
    audit = audit_cost() | {'seconds':perf_counter()-truth_start}
    actions = [(method, order) for order in range(1, min(5, d)+1) for method in METHODS]
    rng.shuffle(actions)
    completed = completed or {}
    rows = []
    def record(row):
        rows.append(row)
        if checkpoint:
            checkpoint(row, len(rows), len(actions))

    cold_start = True
    # Exclude score-generation calls even when subsequently timing shared model caches.
    for method, order in actions:
        if (method, order) in completed:
            rows.append(completed[method, order])
            continue
        if method == 'shapiq_fsii_sampled':
            budget = min(coalition_budget or max(2,sampled_budget(d,order)), full+1)
            if budget == full+1 or (order == d and coalition_budget is None):
                status = 'saturates_full_grid'
            elif budget < sum(comb(d,j) for j in range(order+1)):
                status = 'insufficient_budget'
            else:
                status = None
            if status:
                record(dict(method=method, order=order, status=status))
                continue
        evaluate, cost = make_evaluator(timing_mode == 'standalone' or cold_start)
        cold_start = False
        def search(k):
            return run_search(anchors, groups, evaluate, epsilon=.05, reference_cutoff=True,
                              max_order=k, max_nodes=None, batch_size=batch_size)
        game = DonorGame(anchors, recipients, groups, evaluate)
        try:
            support, values, predicted, measured = fit_method(
                method, order, game, masks, search, seed % (2**32), coalition_budget)
        except UnidentifiableDesign:
            record(dict(method=method, order=order, status='rank_deficient'))
            continue
        measured.update(cost())
        focus = values[:, 0, 0]
        terms = [(int(m),float(v)) for m,v in zip(support, focus) if m]
        strongest = max((item for item in terms if item[1] != 0),
                        key=lambda item:abs(item[1]), default=(0,0))[0]
        removals = [s for s in range(1,full+1) if s.bit_count()==strongest.bit_count()]
        impacts = np.abs(native_audit[full]-native_audit[full ^ np.asarray(removals,dtype=int)])
        drop = abs(native_audit[full]-native_audit[full ^ strongest])
        local_terms = [dict(groups=np.flatnonzero(selector_bits([m],d)[0]).tolist(),value=v)
                       for m,v in terms]
        record(dict(method=method, order=order, status='ok', **measured,
            scores=interior_score(same[:-1,1:],predicted[:-1,1:],masks,d),
            fresh_scores=interior_score(fresh[:-1,1:],predicted[:-1,1:],masks,d),
            endpoint_scores=score(same[-1,1:],predicted[-1,1:]), terms_count=len(terms),
            local_baseline=float(focus[support==0].item()),local_truth=float(same[-1,0,0]),
            local_prediction=float(predicted[-1,0,0]),local_terms=local_terms,
            strongest_removal=drop if strongest else None,
            mean_matched_size_removal=float(impacts.mean()) if strongest else None,
            removal_candidates=len(removals),
            **factorial_audit(native_audit, support, focus, strongest, method)))
    attach_index_errors(rows)
    return dict(rows=rows, probe_masks=masks, truth_cost=audit, native_audit_cube=native_audit.tolist(),
                donor_redraw_error=score(fresh[:-1,1:],same[:-1,1:]))
