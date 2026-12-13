"""One reproducible passage/seed replay of the extended Qwen token-deletion study."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from deletion_core.fit import (BASIS, BUDGETS, comparator_fits, fit_seed, lattice_fits,
                               local_r2, proxy_fit, write_rows)
from deletion_report import diagnose, mobius
from frontier_analysis import probes
from frontier_games import _banks
from frontier_methods import product_coefficients
from frontier_protocol import seed_for
from frontier_store import arrays, clean, save


def budgets_for(d):
    if d not in (8, 9, 10):
        raise ValueError(f'Unsupported number of editable positions: {d}')
    return tuple(b << (d - 8) for b in BUDGETS)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _randomize(case, d, original, saved_validation, replicate):
    """Reuse the preexisting seed-zero design. New repeats vary all random inputs."""
    if replicate == 0:
        return original, saved_validation
    sampler = seed_for('qwen-deletion-extended', case, replicate, 'anchors')
    touched = original['positions']
    ids = np.asarray(original['anchors'][0], dtype='<i4')
    anchors, fresh = _banks(ids, touched, {}, None, 'deletion', sampler)
    probes_seed = seed_for('qwen-deletion-extended', case, replicate, 'validation')
    masks, _ = probes(d, probes_seed, complete=True, count=len(saved_validation))
    return dict(positions=touched, anchors=anchors, baseline=anchors[1], fresh=fresh), masks['validation']


def _top_deletions(values, degrees):
    """Tie-aware recovery is scored separately; mask lists document illustrative examples."""
    strengths = np.linalg.norm(mobius(values[::-1]), axis=1)
    result = {}
    for order in (2, 3):
        at_order = np.flatnonzero(degrees == order)
        ordered = at_order[np.lexsort((at_order, -strengths[at_order]))]
        result[str(order)] = [dict(mask=int(i), effect_norm=float(strengths[i])) for i in ordered[:3]]
    return result


def _truth_summary(y, degrees, weights):
    energy = np.square(product_coefficients(y, .8)).sum(axis=1)
    total = energy[1:].sum()
    return dict(variance=float(weights @ np.square(y - weights @ y).sum(axis=1)),
                variance_share_by_order={str(k):float(energy[degrees == k].sum()/total)
                                         for k in range(1, int(degrees.max())+1)} if total else {},
                strongest_local_deletions=_top_deletions(y, degrees))


def _read_cube(source, d):
    with np.load(source/'truth.npz', allow_pickle=False) as data:
        if not bool(data['complete']) or not np.array_equal(data['m_local'], np.arange(1 << d)):
            raise ValueError('Expected a complete reference cube in retained-mask order')
        y, val, keys = (data[key] for key in ('y_local', 'm_validation', 'physical_ids'))
        if (y.shape != (1 << d,129) or keys.shape != (1 << d,) or val.shape != (128,)
                or not np.isfinite(y).all() or (y < 0).any()
                or not np.allclose(y.sum(axis=1), 1., atol=2e-6, rtol=0)):
            raise ValueError('Invalid reference values, validation design or physical identities')
        np.testing.assert_array_equal(y[val], data['y_validation'])
    return y, val, keys


def _fit(source, destination, job, y, val, keys, intervention):
    case, d, replicate, budgets = (job[k] for k in ('case','d','replicate','budgets'))
    degree = np.fromiter((i.bit_count() for i in range(len(y))), dtype=int)
    weights = .8**degree * .2**(d-degree)
    uniform = np.full(len(y), 1/len(y))
    w_val = np.full(len(val), 1/len(val))
    result = dict(**job, validation_draws=len(val), validation_distinct_inputs=len(np.unique(keys[val])),
                  full_grid_distinct_inputs=len(np.unique(keys)), truth=_truth_summary(y, degree, weights),
                  fits=[], displays=[], targets=[])
    if any(local_r2(target, target, weights_) is None for target, weights_ in
           ((y, weights), (y, uniform), (y[val], w_val))):
        result.update(status='excluded', reason='undefined local, uniform, or validation variance')
        return result

    fits = {}
    timings = []
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        folder = Path(tmp)/case/'deletion'
        folder.mkdir(parents=True)
        save(folder/'intervention.json', intervention)
        if replicate == 0:
            (folder/'truth.npz').symlink_to((source/'truth.npz').resolve())
        else:
            np.savez(folder/'truth.npz', complete=True, y_local=y, physical_ids=keys,
                     m_local=np.arange(len(y)), m_validation=val, y_validation=y[val])
        for row, pred, bought in lattice_fits(folder, y, keys, val, budgets):
            fits[row['method'], row['budget']] = (row, pred, bought)
        for name in ('lattice_trace.npz','lattice_checkpoints.csv'):
            (folder/name).replace(destination/name)
    for row, pred, bought in comparator_fits(y, keys, val, budgets, case, timings, replicate=replicate):
        fits[row['method'], row['budget']] = (row, pred, bought)
    write_rows(destination/'order_replays.csv', timings)
    bases = dict(BASIS)
    if job['include_proxy']:
        bases['proxyshap'] = 'retained'
        predictions = {}
        def keep_prediction(budget, pred, bought):
            predictions[budget] = (pred, bought)
        for row in proxy_fit(y, keys, val, budgets, case, replicate=replicate, on_prediction=keep_prediction):
            fits['proxyshap', row['budget']] = (row, *predictions.pop(row['budget']))

    assert len(fits) == len(budgets)*len(bases)
    acquisition = {}
    for budget in budgets:
        union = np.unique(np.concatenate([fits[method, budget][2] for method in bases]))
        unseen = ~np.isin(keys, union)
        unseen_mass = weights[unseen].sum()
        for method, native_basis in bases.items():
            row, pred, bought = fits[method, budget]
            if (not np.isfinite(pred).all() or keys[-1] not in bought or
                len(np.unique(bought)) != row['queries'] or row['queries'] > budget):
                raise ValueError(f'Invalid paid design or predictor for {case}/{method}/{budget}')
            acquisition[f'{method}_{budget}'] = bought
            compact = budget in (len(y)//2, 7*len(y)//8)
            stats, displays, targets = diagnose(y, pred, val, native_basis, compact=compact)
            label = dict(case=case, d=d, replicate=replicate, budget=budget, budget_fraction=budget/len(y), method=method)
            result['displays'].extend(dict(**r, **label) for r in displays)
            result['targets'].extend(dict(**r, **label) for r in targets)
            error = pred - y
            audit_r2 = local_r2(y, pred, weights)
            if method == 'proxyshap' and not np.isclose(row['score'], audit_r2, rtol=0., atol=1e-10):
                raise ValueError('ProxySHAP audit used the wrong selected predictor')
            metrics = dict(audit_r2=audit_r2, uniform_r2=local_r2(y, pred, uniform),
                           local_tv=float(.5 * weights @ abs(error).sum(axis=1)), **stats,
                           common_unseen_n=int(unseen.sum()), common_unseen_mass=float(unseen_mass),
                           common_unseen_r2=(local_r2(y[unseen], pred[unseen], weights[unseen]/unseen_mass)
                                             if unseen_mass > 0 else None),
                           strongest_local_deletions=_top_deletions(pred, degree))
            # The fits and orders stay fixed. These outcomes test sensitivity to edit distance.
            for retention in (.65, .90):
                w = retention**degree * (1.-retention)**(d-degree)
                metrics[f'audit_r2_p{round(100*retention)}'] = local_r2(y, pred, w)
            result['fits'].append(row | label | metrics)
    arrays(destination/'charged_inputs.npz', acquisition)
    result.update(status='ok', common_unseen_methods=list(bases))
    return result


def fit_extended_case(source_folder: Path, destination: Path, replicate: int = 0,
                      include_proxy: bool = True) -> dict:
    """Audit the shared, previously acquired model outputs and atomically commit one shard."""
    source = Path(source_folder)
    dest = Path(destination)
    if source.resolve() == dest.resolve():
        raise ValueError('Keep extended fits separate from the source deletion grid')
    if replicate < 0 or int(replicate) != replicate:
        raise ValueError('Replicate must be a nonnegative integer')
    original = json.loads((source/'intervention.json').read_text())
    condition = json.loads((source/'condition.json').read_text())
    case = condition['case']
    if case != source.parent.name:
        raise ValueError('Passage identifier disagrees with the source directory')
    d = int(condition['d'])
    if len(original['positions']) != d:
        raise ValueError('Number of editable positions disagrees with the source metadata')
    job = dict(schema=1, case=case, d=d, replicate=int(replicate), budgets=list(budgets_for(d)),
               include_proxy=bool(include_proxy), fit_seed=fit_seed(case, replicate),
               truth_sha256=_digest(source/'truth.npz'), original_intervention_sha256=_digest(source/'intervention.json'))
    done = dest/'result.json'
    if done.exists():
        result = json.loads(done.read_text())
        if any(result.get(k) != v for k,v in job.items()):
            raise ValueError('Existing fit differs in configuration or reference data')
        return result
    y, original_validation, keys = _read_cube(source, d)
    intervention, val = _randomize(case, d, original, original_validation, replicate)
    dest.mkdir(parents=True, exist_ok=True)
    save(dest/'design.json', dict(**job, validation=val.tolist(), anchors=intervention['anchors'],
                                  positions=intervention['positions']))
    start = perf_counter()
    with threadpool_limits(limits=1):
        result = _fit(source, dest, job, y, val, keys, intervention)
    result['seconds'] = perf_counter()-start
    result = clean(result)
    save(done, result)
    return result
