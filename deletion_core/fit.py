"""Fit cold-cache predictors and audit their selected predictions on one known finite game."""
import csv
from functools import lru_cache
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from frontier_store import arrays, atomic, save
from .estimators import METHODS, affordable, kernel_draw, sobol_draw, predict
from .lattice import game_path, select

BUDGETS = (64, 96, 128, 160, 192, 224, 240, 256)
BASIS = dict(centered='removed', original='retained', kernel='retained',
             svarm='retained', faithful='retained', sobol='product')


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic(path, write, 'w')


def local_r2(truth, predicted, weights):
    sst = weights @ np.square(truth - weights @ truth).sum(axis=1)
    if sst <= 1e-20:
        return None
    return float(1 - weights @ np.square(truth - predicted).sum(axis=1) / sst)


def fit_seed(case, replicate=0):
    return int.from_bytes(hashlib.sha256(str((20261211, case, 'deletion', replicate)).encode()).digest()[:4], 'little')


def baseline(y):
    return np.broadcast_to(y[-1], y.shape)


def comparator_fits(y, keys, val, budgets, case, timing, *, replicate=0):
    """Select orders using acquired validation responses. Record all charged input IDs."""
    d = len(y).bit_length() - 1
    seed = fit_seed(case, replicate)
    val_y = y[val]
    val_weights = np.full(len(val), 1 / len(val))
    fixed = np.unique(np.r_[keys[val], keys[-1]])
    draws = [lru_cache(maxsize=len(budgets))(lambda n, fn=fn: fn(d, n, seed)) for fn in (kernel_draw, sobol_draw)]
    # Keep only integer masks for pricing. A shapiq sampler owns a larger
    # collection of design arrays and dictionaries for each candidate size.
    price_masks = [lru_cache(maxsize=None)(lambda n, draw=draw: (draw(n)[0], None)) for draw in draws]
    for method in METHODS:
        draw = draws[int(method == 'sobol')]
        cache = {}
        for budget in budgets:
            n = affordable(budget, keys, val, price_masks[int(method == 'sobol')])
            if n not in cache:
                best = baseline(y)
                order = 0
                best_validation = local_r2(val_y, best[val], val_weights)
                purchased = np.array([keys[-1]])
                fit_ids = purchased
                if n:
                    masks, sampler = draw(n)
                    fit_ids = np.unique(np.r_[keys[masks], keys[-1]])
                    purchased = np.union1d(fixed, fit_ids)
                    # Only y[masks] enters the fitting procedure. Validation chooses order.
                    started = perf_counter()
                    choices = predict(method, d, masks, sampler, y[masks], seed)
                    for candidate_order, candidate in choices:
                        assert np.isfinite(candidate).all()
                        score = local_r2(val_y, candidate[val], val_weights)
                        timing.append(dict(case=case, method=method, selector_design=n, order=candidate_order,
                                           elapsed_replay_seconds=perf_counter()-started, validation_r2=score))
                        if score > best_validation + 1e-8:
                            order, best, best_validation = candidate_order, candidate, score
                cache[n] = (best, order, best_validation, purchased, fit_ids)
            best, order, best_validation, purchased, fit_ids = cache[n]
            yield (dict(method=method, budget=budget, queries=len(purchased), order=order,
                        selector_budget=n, fit_queries=len(fit_ids),
                        validation_r2=best_validation), best, purchased)


def lattice_fits(folder, y, keys, val, budgets):
    start = perf_counter()
    checkpoints, trace = game_path(folder)
    replay_seconds = perf_counter() - start
    arrays(folder/'lattice_trace.npz', trace)
    write_rows(folder/'lattice_checkpoints.csv', checkpoints)
    np.testing.assert_array_equal(trace['physical_ids'], keys)
    for selected in select(checkpoints, budgets):
        method = selected['method']
        cold = [r for r in checkpoints if r['method'] == method and
                r['block_kind'] == 'paid-block' and r['total_queries'] <= selected['budget']]
        paid = np.array([keys[-1]])
        if cold:
            fit_count = max(r['fit_queries'] for r in cold)
            bought_fit = trace['paid_ids_in_order'][:fit_count]
            paid = np.union1d(bought_fit, keys[val])
        else:
            fit_count = 1
        assert len(paid) == selected['selection_queries']
        values = baseline(y)
        if selected['block_kind'] != 'intact':
            n = selected['terms'] + 1
            terms = trace['support'][:n]
            masks = np.arange(len(y))
            if method == 'centered':
                masks = masks[::-1]
            design = (masks[:, None] & terms) == terms
            values = design @ trace[method][:n]
        yield (dict(method=method, budget=selected['budget'], queries=len(paid),
                    fit_queries=fit_count, selected_checkpoint_queries=selected['total_queries'],
                    order=selected['order'], validation_r2=selected['validation_r2'],
                    selected_terms=selected['terms'], full_path_replay_seconds=replay_seconds,
                    search_replay_to_cap_seconds=max((r['search_replay_seconds'] for r in cold), default=0.),
                    search_stop=str(trace['search_status'])), values, paid)


def fit_case(folder):
    from deletion_report import diagnose
    folder = Path(folder)
    case = folder.parent.name
    with np.load(folder/'truth.npz') as data:
        y, val, keys = (data[k] for k in ('y_local', 'm_validation', 'physical_ids'))
        assert data['complete'] and np.array_equal(data['m_local'], np.arange(len(y)))
        np.testing.assert_array_equal(data['y_validation'], y[val])
    if y.shape != (256, 129) or keys.shape != (256,) or not np.isfinite(y).all():
        raise ValueError(f'Unexpected truth grid for {case}')
    degree = np.array([k.bit_count() for k in range(len(y))])
    weights = .8**degree * .2**(8-degree)
    uniform = np.full(len(y), 1/len(y))
    if any(local_r2(target, target, weights_) is None for target, weights_ in
           ((y, weights), (y[val], np.full(len(val), 1/len(val))))):
        save(folder/'excluded.json', dict(reason='undefined local or validation variance', case=case))
        return
    selected = {}; stages = []
    for stream in (lattice_fits(folder, y, keys, val, BUDGETS), comparator_fits(y, keys, val, BUDGETS, case, stages)):
        for row, prediction, bought in stream:
            assert len(np.unique(bought)) == row['queries'] <= row['budget']
            assert (keys[-1] in bought) and np.isfinite(prediction).all()
            selected[row['method'], row['budget']] = row, prediction, bought
    assert len(selected) == len(BASIS) * len(BUDGETS)
    fits = []; displays = []; targets = []; acquired = {}
    for budget in BUDGETS:
        # The same audit-only inputs for all methods, in addition to the complete-grid outcome.
        union = np.unique(np.concatenate([selected[m, budget][2] for m in BASIS]))
        unseen = ~np.isin(keys, union)
        unseen_mass = weights[unseen].sum()
        for method, native_basis in BASIS.items():
            row, pred, bought = selected[method, budget]
            label = dict(case=case, method=method, budget=budget, seed=0)
            acquired[f'{method}_{budget}'] = bought
            error = pred - y
            stats, drows, trows = diagnose(y, pred, val, native_basis, compact=budget in (128, 224))
            fits.append(dict(row, **{'case': case, 'seed': 0}, audit_r2=local_r2(y, pred, weights),
                             uniform_r2=local_r2(y, pred, uniform),
                             local_tv=float(.5 * weights @ abs(error).sum(axis=1)),
                             common_unseen_n=int(unseen.sum()), common_unseen_mass=float(unseen_mass),
                             common_unseen_r2=(local_r2(y[unseen], pred[unseen], weights[unseen]/unseen_mass)
                                               if unseen_mass > 0 else None),
                             unique_inputs=len(np.unique(keys)), **stats))
            displays.extend(dict(item, **label) for item in drows)
            targets.extend(dict(item, **label) for item in trows)
    write_rows(folder/'order_replays.csv', stages)
    arrays(folder/'charged_inputs.npz', acquired)
    write_rows(folder/'displays.csv', displays)
    write_rows(folder/'targets.csv', targets)
    write_rows(folder/'fits.csv', fits)


def proxy_fit(y, physical_ids, validation, budgets, case, *, replicate=0, on_prediction=None):
    """Official isolated order-one XGBoost ProxySHAP and diagnostic raw-tree output.

    Validation can select the intact-only fallback using the same +1e-8 rule as
    the primary estimators. Report raw fitted scores separately from selection.
    Only affordable requested coalition outputs are ever sent to the worker.
    """
    from frontier_methods import _decode_cube
    from frontier_proxy import _worker, _send, _receive, fit_proxy

    d = len(y).bit_length() - 1
    seed = fit_seed(case, replicate)
    val = np.asarray(validation, dtype=int)
    keys = np.asarray(physical_ids, dtype=int)
    degree = np.array([m.bit_count() for m in range(len(y))])
    weights = .8**degree * .2**(d-degree)
    val_weights = np.full(len(val), 1/len(val))
    intact = baseline(y)

    @lru_cache(maxsize=None)
    def draw(n):
        worker = _worker()
        _send(worker.stdin, op='design', d=d, order=1, budget=n, seed=seed)
        return _receive(worker.stdout)['masks'], None

    cache = {}; rows = []
    for budget in budgets:
        n = affordable(budget, keys, val, draw)
        if n not in cache:
            pred, raw = intact, intact
            bought = np.array([keys[-1]])
            nonzero = 0
            if n:
                masks, _ = draw(n)
                def purchased(requested):
                    np.testing.assert_array_equal(masks, requested)
                    return y[masks]
                support, coef, raw, _ = fit_proxy(d, 1, purchased, n, seed)
                pred = _decode_cube(d, support, coef, 'subset', .8)
                norms = np.linalg.norm(coef, axis=1)
                nonzero = int(np.sum((support != 0) & (norms > 1e-12*max(1., norms.max()))))
                bought = np.unique(keys[np.r_[masks, val, len(y)-1]])
            val_r2 = local_r2(y[val], pred[val], val_weights)
            keep = n > 0 and val_r2 > local_r2(y[val], intact[val], val_weights) + 1e-8
            selected = pred if keep else intact
            stats = dict(order=int(keep), queries=len(bought), native_nonzero=nonzero if keep else 0,
                            score=local_r2(y, selected, weights),
                            proxy_attribution_score=local_r2(y,pred,weights),
                            proxy_raw_score=local_r2(y,raw,weights), fitted_order=int(n > 0))
            cache[n] = (stats, selected if on_prediction else None, bought)
        stats, pred, bought = cache[n]
        assert stats['queries'] <= budget
        if on_prediction is not None:
            on_prediction(budget, pred, bought)
        rows.append(dict(case=case, method='proxyshap', budget=budget, selector_budget=n, **stats))
    return rows
