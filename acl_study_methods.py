"""Finite intervention games for the ACL audit. Text IDs use NumPy C order.

Searches see a private, initially empty scalar oracle. The exhaustive audit and
all ranking/variance calculations run after fitting and never inform the search.
Bit i refers to slot i. Each mask selects recipient slots, copying the rest from
one coherent donor row before averaging model responses over the reference bank.
"""

from functools import lru_cache, partial
from importlib.metadata import version
from math import lcm, prod
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from compare_shap import InvalidEstimate, SHAPIQ_VERSION, UnidentifiableDesign, _values
from compare_shap_sampled import fit_sampled_ksii
from fair_lattice import fit_lattice

KERNELS = tuple(f"kernel{i}" for i in range(1, 6))
ALL_KERNELS = (*KERNELS, "kernel6")
METHODS = (
    "lattice",
    *KERNELS,
    "pair_screen",
    "ridge_fixed",
    "ridge_matched",
    "sparse_all_orders",
    "empirical_grid",
)
LATTICE_SETTINGS = {
    "lattice": (0.05, True),
    "lattice_no_cutoff": (0.05, False),
    "lattice_tight": (0.01, True),
}
LIVE_METHODS = METHODS
REPLAY_METHODS = (*METHODS, "lattice_no_cutoff", "lattice_tight", "kernel6")


@lru_cache(maxsize=24)
def _layout(shape):
    if not 1 <= len(shape) <= 6 or any(q not in (2, 3) for q in shape):
        raise ValueError("Expected one through six binary or ternary slots")
    size = prod(shape)
    rows = np.stack(np.unravel_index(np.arange(size), shape), axis=1)
    weights = np.array([prod(shape[i + 1 :]) for i in range(len(shape))])
    masks = np.arange(1 << len(shape))
    bits = (masks[:, None] & (1 << np.arange(len(shape)))) != 0
    order = bits.sum(axis=1)
    chars = 1.0 - 2.0 * (order[masks[:, None] & masks] % 2)
    return rows, weights, masks, bits, order, chars


@lru_cache(maxsize=1024)
def _split(shape, seed):
    """Disjoint training donors, recipients and fresh donors; balance when possible."""
    rows, w, *_ = _layout(shape)
    n, period = len(rows), lcm(*shape)
    rng = np.random.default_rng(seed)

    def count(desired, fraction):
        upper = max(1, min(desired, n // fraction))
        return upper // period * period if upper >= period else upper

    sizes = [count(9, 6), count(12, 3)]
    available = np.ones(n, dtype=bool)
    selected = []
    for size in sizes:
        if size % period == 0:
            # A marginally balanced candidate can be rejected when it duplicates
            # a previous row. Restart the design using whole balanced orbits if
            # repeated rejection occurs on a small, densely sampled game.
            for _ in range(256):
                coords = np.column_stack([rng.permutation(np.arange(size) % q) for q in shape])
                ids = coords @ w
                if len(np.unique(ids)) == size and available[ids].all():
                    break
            else:
                return _orbit_split(shape, sizes, seed)
        else:
            ids = rng.choice(np.flatnonzero(available), size=size, replace=False)
        available[ids] = False
        selected.append(ids)
    return *selected, np.flatnonzero(available)


def _orbit_split(shape, sizes, seed):
    rows, w, *_ = _layout(shape)
    rng = np.random.default_rng(seed)
    perm = [rng.permutation(q) for q in shape]
    shift = (
        np.stack(
            [p[(np.argsort(p)[rows[:, j]] + 1) % q] for j, (p, q) in enumerate(zip(perm, shape))],
            axis=1,
        )
        @ w
    )
    available = np.ones(len(rows), dtype=bool)
    groups = []
    for i in rng.permutation(len(rows)):
        if available[i]:
            cycle = []
            while available[i]:
                cycle.append(i)
                available[i] = False
                i = shift[i]
            groups.extend(cycle)
    a, b = sizes
    return tuple(np.split(np.asarray(groups), [a, a + b]))


def _hybrids(layout, donor_ids, recipient_ids):
    rows, w, _, bits, *_ = layout
    return ((bits * w) @ rows[recipient_ids].T)[:, :, None] + (((~bits) * w) @ rows[donor_ids].T)[
        :, None, :
    ]


@lru_cache(maxsize=24)
def _raw_design(shape):
    """Orthonormal categorical tensor basis, including the full slot interaction."""
    rows, _, masks, bits, order, _ = _layout(shape)
    basis = []
    for j, q in enumerate(shape):
        contrasts = (
            np.array([[1.0], [-1.0]])
            if q == 2
            else np.array(
                [
                    [1.224744871391589, 0.707106781186548],
                    [-1.224744871391589, 0.707106781186548],
                    [0.0, -1.414213562373095],
                ]
            )
        )
        basis.append(contrasts[rows[:, j]])
    cols = [np.ones((len(rows), 1))]
    widths = []
    term_masks = [0]
    for k in range(1, len(shape) + 1):
        for m in masks[order == k]:
            block = cols[0]
            for j in np.flatnonzero(bits[m]):
                block = (block[:, :, None] * basis[j][:, None, :]).reshape(len(rows), -1)
            cols.append(block)
            term_masks.extend([int(m)] * block.shape[1])
        widths.append(sum(c.shape[1] for c in cols))
    return np.concatenate(cols, axis=1), widths, np.asarray(term_masks)


def _ridge_predict(shape, paid, obs):
    """Choose degree and shrinkage using only purchased texts. Keep observed values."""
    X, widths, _ = _raw_design(shape)
    if len(paid) == len(X):
        out = np.empty(len(X))
        out[paid] = obs
        return out, {"selected_degree": None, "ridge_alpha": None, "all_raw_observed": True}
    if len(paid) < 3:
        out = np.full(len(X), obs.mean())
        out[paid] = obs
        return out, {"selected_degree": 0, "ridge_alpha": None}
    nt = max(2, 3 * len(paid) // 4)
    train, val = paid[:nt], paid[nt:]

    def predictions(xx, yy, test, alphas):
        # Centering fits an unpenalized intercept. Diagonalize the smaller
        # system once, then reuse the factorization across all shrinkages.
        mu = xx.mean(axis=0)
        yc = yy - yy.mean()
        a = xx - mu
        b = test - mu
        if a.shape[0] <= a.shape[1]:
            ev, vec = np.linalg.eigh(a @ a.T)
            left = (b @ a.T) @ vec
            right = vec.T @ yc
        else:
            ev, vec = np.linalg.eigh(a.T @ a)
            left = b @ vec
            right = vec.T @ (a.T @ yc)
        return [
            yy.mean() + left @ (right / (np.maximum(ev, 0.0) + len(yy) * alpha)) for alpha in alphas
        ]

    best = None
    for k, width in enumerate(widths[:5], 1):
        alphas = (0.001, 0.02, 0.1)
        preds = predictions(X[train, 1:width], obs[:nt], X[val, 1:width], alphas)
        for pred, alpha in zip(preds, alphas):
            trial = (float(np.mean((pred - obs[nt:]) ** 2)), k, alpha)
            if best is None or trial < best:
                best = trial
    _, k, alpha = best
    sub = X[:, 1 : widths[k - 1]]
    (out,) = predictions(sub[paid], obs, sub, (alpha,))
    out[paid] = obs
    return out, {"selected_degree": k, "ridge_alpha": alpha}


def _sparse_predict(shape, paid, obs):
    """Select a sparse tensor polynomial without specifying any interaction degree.

    Orthogonal matching pursuit on 3/4 of purchased texts considers every
    nonconstant contrast at every step. Choose the prefix minimizing error on
    the other purchased texts (including the intercept-only model). Refit its
    coefficients on all purchased texts; cached observations stay exact.
    """
    X, _, term_masks = _raw_design(shape)
    ntrain = max(1, min(len(paid) - 1, 3 * len(paid) // 4))
    train, val = X[paid[:ntrain]], X[paid[ntrain:]]
    y = obs[:ntrain]
    mu = train[:, 1:].mean(axis=0)
    centered = train[:, 1:] - mu
    norms = np.linalg.norm(centered, axis=0)
    varying = norms > 1e-12
    cols = np.flatnonzero(varying) + 1
    dictionary = centered[:, varying] / norms[varying]
    residual = y - y.mean()
    initial_norm = np.linalg.norm(residual)
    best_loss = np.mean((obs[ntrain:] - y.mean()) ** 2) if len(val) else 0.0
    tolerance = 1e-13 * best_loss
    # QR updates fit the active set at each step. The rank constraint reserves
    # one train degree of freedom for the intercept and prevents singular fits.
    selected = []
    available = np.ones(len(cols), dtype=bool)
    best = []
    max_steps = min(ntrain - 1, len(cols))
    orthogonal = np.empty((ntrain, max_steps))
    val_orthogonal = np.empty((len(val), max_steps))
    val_pred = np.full(len(val), y.mean())
    for _ in range(max_steps):
        if not available.any() or np.linalg.norm(residual) <= 1e-12 * initial_norm:
            break
        scores = np.abs(dictionary.T @ residual)
        i = int(np.argmax(np.where(available, scores, -np.inf)))
        available[i] = False
        direction = dictionary[:, i].copy()
        column = int(cols[i])
        val_direction = (val[:, column] - mu[column - 1]) / norms[column - 1]
        rank = len(selected)
        if rank:
            q = orthogonal[:, :rank]
            proj = q.T @ direction
            direction -= q @ proj
            val_direction -= val_orthogonal[:, :rank] @ proj
        length = np.linalg.norm(direction)
        if length < 1e-10:
            continue
        direction /= length
        val_direction /= length
        orthogonal[:, rank] = direction
        val_orthogonal[:, rank] = val_direction
        weight = direction @ residual
        residual -= weight * direction
        val_pred += weight * val_direction
        selected.append(column)
        loss = np.mean((val_pred - obs[ntrain:]) ** 2)
        if loss < best_loss - tolerance:
            best_loss, best = loss, selected.copy()
            if best_loss <= tolerance:
                break
    features = [0, *best]
    coef = np.linalg.lstsq(X[paid][:, features], obs, rcond=None)[0]
    out = X[:, features] @ coef
    out[paid] = obs
    support = term_masks[features].tolist()
    return out, {
        "selected_degree": max(s.bit_count() for s in support),
        "max_order": max(s.bit_count() for s in support),
        "raw_selected_contrasts": features,
        "raw_selected_slot_masks": support,
        "raw_contrast_coefficients": coef.tolist(),
        "selected_nonconstant_contrasts": len(best),
        "raw_dictionary_size": X.shape[1] - 1,
        "validation_mse": float(best_loss),
        "validation_inputs": len(val),
    }


def fit_method(method, shape, raw_oracle, seed, *, budget=None, complementary=False):
    """Run one cold fit; oracle requests flat unique raw IDs, returns scalar scores.

    Return (predictions, JSON-safe info). Predictions index [selector,recipient].
    With complementary=True fit a separate published-item readout. Two opposing
    anchors are both recipients. Both orientations identify every raw score from
    the donor-game response and the observed endpoint values.
    """
    started = perf_counter()
    shape = tuple(shape)
    d = len(shape)
    layout = _layout(shape)
    rows, w, masks, bits, _, _ = layout
    if complementary:
        if any(q != 2 for q in shape):
            raise ValueError("Complementary inversion requires binary slots")
        pivot = int(np.random.default_rng(seed).integers(len(rows)))
        donors = recipients = np.array([pivot, len(rows) - 1 - pivot])
    else:
        donors, recipients, _ = _split(shape, int(seed))
    ids = _hybrids(layout, donors, recipients)
    cache = np.full(len(rows), np.nan)
    calls = 0
    oracle_seconds = 0.0

    def pay(indices):
        nonlocal calls, oracle_seconds
        indices = np.asarray(indices, int)
        pending = np.unique(indices[np.isnan(cache[indices])])
        if len(pending):
            tick = perf_counter()
            values = np.asarray(raw_oracle(pending), dtype=float).reshape(-1)
            oracle_seconds += perf_counter() - tick
            if len(values) != len(pending) or not np.isfinite(values).all():
                raise ValueError("The raw oracle must return one finite number per input")
            cache[pending] = values
            calls += 1
        return cache[indices]

    pred = None
    if method in LATTICE_SETTINGS:
        epsilon, cutoff = LATTICE_SETTINGS[method]
        _, out = fit_lattice(
            rows[donors],
            rows[recipients],
            [(i,) for i in range(d)],
            lambda r: pay(r @ w)[:, None],
            [],
            include_coefficients=True,
            return_predictions=False,
            epsilon=epsilon,
            reference_cutoff=cutoff,
            counters=lambda: {
                "unique_inputs": int(np.isfinite(cache).sum()),
                "request_batches": calls,
            },
        )
        support = np.asarray(out["support"], int)
        pred = ((masks[:, None] & support) == support) @ out["coefficients"][:, :, 0]
        meta = {
            k: out[k]
            for k in (
                "status",
                "max_order",
                "epsilon",
                "reference_cutoff",
                "converged",
                "paid_terms",
                "computed_nodes",
                "expanded_nodes",
                "anchor_mse",
                "anchor_variance",
                "milestones",
                "support",
                "visits",
                "paid_blocks",
            )
        }
    elif method in ALL_KERNELS:
        import shapiq

        if version("shapiq") != SHAPIQ_VERSION:
            raise RuntimeError(f"This study validates shapiq=={SHAPIQ_VERSION}")
        k = int(method[6:])
        n_masks = len(masks)
        if k > d:
            raise ValueError("Kernel interaction order exceeds dimension")
        # Reproduce the 48- and 56-selector six-slot pilot. Larger orders are
        # allowed the complete selector design, and charged for every query.
        fraction = (0.375, 0.75, 0.875, 1.0, 1.0, 1.0)[k - 1]
        allowance = min(n_masks, max(2 * d + 2, int(np.ceil(n_masks * fraction / 2)) * 2))
        if d <= 4 and k >= 2:
            # At four slots, dropping two complementary pairs can make the
            # second-order weighted design singular even on a 12/16 grid.
            allowance = n_masks
        meta = {"requested_order": k, "selector_budget": allowance}

        def game(selected):
            keys = np.asarray(selected, int) @ (1 << np.arange(d))
            return pay(ids[keys]).mean(axis=2)[:, :, None]

        try:
            support, coef, out = fit_sampled_ksii(
                "shapiq_kernel",
                game,
                d,
                k,
                allowance,
                seed,
                SimpleNamespace(KernelSHAPIQ=partial(shapiq.KernelSHAPIQ, pairing_trick=True)),
                _values,
            )
        except (UnidentifiableDesign, InvalidEstimate) as err:
            meta.update(status="unidentifiable", reason=str(err))
        else:
            pred = ((masks[:, None] & support) == support) @ coef[:, :, 0]
            meta.update(
                status="ok",
                support=support.tolist(),
                paid_terms=len(support) - 1,
                max_order=k,
                sampled_masks=out["sampled_masks"],
            )
    elif method == "pair_screen":
        single = 1 << np.arange(d)
        end = len(masks) - 1
        low = pay(ids[np.r_[0, single]]).mean(axis=2)
        high = pay(ids[np.r_[end, end ^ single]]).mean(axis=2)
        main = low[1:] - low[:1]
        strength = (main**2 + (high[1:] - high[:1]) ** 2).mean(axis=1)
        chosen = np.argsort(-strength, kind="stable")[:2]
        pred = low[:1] + bits @ main
        support = [0, *single.tolist()]
        if d >= 2:
            pair = int(single[chosen].sum())
            support.append(pair)
            delta = pay(ids[pair]).mean(axis=1) - low[0] - main[chosen].sum(axis=0)
            pred += ((masks & pair) == pair)[:, None] * delta
        meta = {
            "status": "ok",
            "support": support,
            "max_order": min(d, 2),
            "paid_terms": len(support) - 1,
        }
    elif method in ("ridge_matched", "ridge_fixed", "sparse_all_orders"):
        if method != "ridge_matched":
            budget = min(len(rows), max(8, round(len(rows) / 3)))
        if budget is None or not 1 <= budget <= len(rows):
            raise ValueError("Matched regression requires a valid paid lattice input count")
        rng = np.random.default_rng(seed + 300)
        if complementary:
            other = np.setdiff1d(np.arange(len(rows)), donors)
            ix = rng.permutation(np.r_[donors, rng.permutation(other)[: max(0, budget - 2)]])
        else:
            ix = rng.permutation(len(rows))[:budget]
        fit_raw = _sparse_predict if method == "sparse_all_orders" else _ridge_predict
        raw_estimate, details = fit_raw(shape, ix, pay(ix))
        pred = raw_estimate[ids].mean(axis=2)
        meta = dict(status="ok", raw_budget=int(budget), **details)
    elif method == "empirical_grid":
        pred = pay(ids).mean(axis=2)
        meta = {"status": "ok", "max_order": d, "paid_terms": len(masks) - 1}
    else:
        raise ValueError(f"Unknown method {method!r}")
    if pred is not None and complementary:
        # For recipient A and donor B (or vice versa), the other half of the
        # donor average is that recipient's endpoint. Each raw point occurs in
        # both orientations. Average the two estimates at its physical row ID.
        base = pay(donors)
        est = np.zeros(len(rows))
        for col in (0, 1):
            est[ids[:, col, 1 - col]] += pred[:, col] - 0.5 * base[col]
        cached = est.copy()
        seen = np.isfinite(cache)
        cached[seen] = cache[seen]
        meta.update(raw_prediction=est.tolist(), raw_prediction_cached=cached.tolist())
    elapsed = perf_counter() - started
    paid = np.flatnonzero(np.isfinite(cache))
    meta.update(
        method=method,
        seed=int(seed),
        donor_ids=donors.tolist(),
        recipient_ids=recipients.tolist(),
        raw_ids=paid.tolist(),
        unique_inputs=len(paid),
        request_batches=calls,
        fit_seconds=elapsed,
        oracle_seconds=oracle_seconds,
        algorithm_seconds=elapsed - oracle_seconds,
    )
    return pred, meta


def _fractions(energy, order):
    energy = np.array(energy, float, copy=True)
    energy[0] = 0.0
    bins = np.bincount(order, weights=energy, minlength=int(order.max()) + 1)
    variance = float(bins.sum())
    return (bins / variance).tolist() if variance > 1e-14 else [None] * len(bins)


def raw_structure(raw, shape):
    """Independent exact product-law ANOVA of the raw model-score function."""
    shape = tuple(shape)
    dims = len(shape)
    values = np.asarray(raw, float).reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite raw audit table")
    _, _, masks, _, order, _ = _layout(shape)
    components = []
    energy = []
    for mask in masks:
        outside = tuple(i for i in range(dims) if not mask & (1 << i))
        mean = values.mean(axis=outside, keepdims=True)
        sub = (int(mask) - 1) & int(mask)
        if mask:
            while True:
                mean = mean - components[sub]
                if sub == 0:
                    break
                sub = (sub - 1) & int(mask)
        components.append(mean)
        energy.append(float(np.mean(mean**2)))
    var = float(np.var(values))
    energy[0] = 0.0
    if not np.isclose(sum(energy), var, rtol=2e-10, atol=1e-13):
        raise ArithmeticError("Raw ANOVA energy does not sum to measured variance")
    shares = _fractions(energy, order)
    higher = sum(shares[3:]) if shares[0] is not None else None
    return {
        "raw_variance": var,
        "raw_order_shares": shares,
        "raw_high_order_fraction": higher,
        "raw_order3plus_fraction": higher,
        "raw_term_energy": energy,
    }


def _score(p, t):
    # Each recipient has its own mean; otherwise between-recipient offsets can
    # inflate R² even if all variation induced by interventions is missed.
    error = p - t
    var = float(np.mean((t - t.mean(axis=0)) ** 2))
    mse = float(np.mean(error**2))
    return {
        "r2": float(1.0 - mse / var) if var > 1e-14 else None,
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(mse)),
    }


def _mobius(values, d):
    out = values.copy()
    for i in range(d):
        width = 1 << i
        blocks = out.reshape(-1, 2, width, out.shape[1])
        blocks[:, 1] -= blocks[:, 0]
    return out


def _top_coefficients(c, masks, order):
    candidates = masks[order >= 2]
    strength = (c * c).mean(axis=1)
    ranked = candidates[np.lexsort((candidates, -strength[candidates]))][:5]
    return [
        {
            "mask": int(s),
            "order": int(order[s]),
            "rms": float(np.sqrt(strength[s])),
            "first_recipient_signed": float(c[s, 0]),
        }
        for s in ranked
        if strength[s] > 1e-14
    ]


def _rank_metrics(p_energy, t_energy, masks, order, gold):
    result = {}
    for k in range(1, int(order.max()) + 1):
        members = masks[order == k]
        # Pure order-k energy; ties receive fractional credit rather than
        # spuriously declaring an omitted zero coefficient a successful hit.
        pe, te = p_energy[members], t_energy[members]
        tied_p = np.isclose(pe, pe.max(), rtol=1e-8, atol=1e-14)
        tied_t = np.isclose(te, te.max(), rtol=1e-8, atol=1e-14)
        relevant = np.isin(members, gold)
        result[str(k)] = {
            "model_top_hit": float(tied_t[tied_p].mean()) if te.max() > 1e-14 else None,
            "model_top_utility": float(te[tied_p].mean() / te.max()) if te.max() > 1e-14 else None,
            "annotated_top_hit": float(relevant[tied_p].mean()) if relevant.any() else None,
            "estimated_top_mask": int(members[tied_p][0]) if tied_p.sum() == 1 else None,
            "model_top_mask": int(members[tied_t][0]) if tied_t.sum() == 1 else None,
        }
    return result


def analyze_case(case, raw_values, seed, *, methods=REPLAY_METHODS):
    """Evaluate every declared method, including all failures, on one frozen bank.

    This is a replay: CPU elapsed values describe the stored-response solver;
    use fit_method with live batched inference for loaded-model wall times.
    The independent full-table raw energy never enters model or method fitting.
    """
    shape = tuple(case["shape"])
    d = len(shape)
    layout = _layout(shape)
    _, _, masks, _, order, chars = layout
    raw = np.asarray(raw_values, float).reshape(-1)
    if raw.shape != (prod(shape),):
        raise ValueError("Raw table size does not match the case shape")
    donors, recipients, held = _split(shape, int(seed))
    truth = raw_structure(raw, shape)
    emp = raw[_hybrids(layout, donors, recipients)].mean(axis=2)
    fresh = raw[_hybrids(layout, held, recipients)].mean(axis=2) if len(held) else None
    gold = [sum(1 << int(i) for i in group) for group in case.get("gold_groups", [])]
    if fresh is not None:
        real_walsh = chars @ fresh / len(masks)
        real_energy = (real_walsh**2).mean(axis=1)
        truth.update(
            fresh_order_shares=_fractions(real_energy, order),
            fresh_signed_terms=_top_coefficients(_mobius(fresh, d), masks, order),
        )
    selected = [m for m in methods if m not in ALL_KERNELS or int(m[6:]) <= d]
    if "ridge_matched" in selected and (
        "lattice" not in selected or selected.index("lattice") > selected.index("ridge_matched")
    ):
        raise ValueError("For an exact input match run the lattice before matched ridge")
    rows = []
    comp = []
    publish = case.get("panel") == "published"
    for complementary in [False, True] if all(q == 2 for q in shape) else [False]:
        allowance = None
        for method in selected:
            pred, info = fit_method(
                method,
                shape,
                lambda ids: raw[ids],
                seed,
                budget=allowance,
                complementary=complementary,
            )
            if method == "lattice":
                allowance = info["unique_inputs"]
            info.update(timing_mode="stored_response_replay")
            if complementary:
                if pred is not None:
                    est = np.asarray(info["raw_prediction"])
                    cached = np.asarray(info["raw_prediction_cached"])
                    for tag, values in [("raw", est), ("cached_raw", cached)]:
                        info.update(
                            {
                                f"{tag}_{k}": v
                                for k, v in _score(values[:, None], raw[:, None]).items()
                            }
                        )
                    # Contrast strength uses unnormalized raw model scores in
                    # original slot coordinates, not donor-game mask IDs.
                    est_energy = np.array(raw_structure(est, shape)["raw_term_energy"])
                    info["raw_rank_by_order"] = _rank_metrics(
                        est_energy, np.array(truth["raw_term_energy"]), masks, order, gold
                    )
                    estimate_coeff = chars @ est[layout[3].astype(int) @ layout[1]] / len(masks)
                    info["raw_walsh_coefficients"] = estimate_coeff.tolist()
                comp.append(info)
                continue
            if pred is not None:
                info.update({f"empirical_{k}": v for k, v in _score(pred, emp).items()})
                info.update(
                    predictions=pred.tolist(),
                    top_signed_terms=_top_coefficients(_mobius(pred, d), masks, order),
                )
                if fresh is not None:
                    info.update({f"fresh_{k}": v for k, v in _score(pred, fresh).items()})
                    coeff = chars @ pred / len(masks)
                    pe = (coeff**2).mean(axis=1)
                    info["rank_by_order"] = _rank_metrics(pe, real_energy, masks, order, gold)
                    info["surrogate_order_shares"] = _fractions(pe, order)
                    if method in LATTICE_SETTINGS or method == "empirical_grid":
                        # Post-fit orthogonal projections. They do not reduce the
                        # measured cost of discovering the full surrogate.
                        info["projected_fresh_r2_by_order"] = [
                            _score(chars[:, order <= k] @ coeff[order <= k], fresh)["r2"]
                            for k in range(1, d + 1)
                        ]
                else:
                    info.update(fresh_r2=None, fresh_mae=None, fresh_rmse=None)
            rows.append(info)
    if comp:
        truth["raw_walsh_coefficients"] = (
            chars @ raw[layout[3].astype(int) @ layout[1]] / len(masks)
        ).tolist()
        # Exclude rows observed by either party. Expose denominators: some
        # fully observed or saturated games have no common unseen comparisons.
        lattice = next((r for r in comp if r["method"] == "lattice"), None)
        if lattice is not None:
            for record in comp:
                if "raw_prediction" not in record:
                    continue
                common = np.setdiff1d(np.arange(len(raw)), lattice["raw_ids"] + record["raw_ids"])
                record["common_unqueried_with_lattice"] = len(common)
                for tag, result in [("method", record), ("lattice", lattice)]:
                    value = np.asarray(result["raw_prediction"])
                    record[f"common_unqueried_mae_{tag}"] = (
                        float(np.abs(value[common] - raw[common]).mean()) if len(common) else None
                    )
    return {
        "seed": int(seed),
        "donor_ids": donors.tolist(),
        "recipient_ids": recipients.tolist(),
        "fresh_donor_count": len(held),
        "truth": truth,
        "rows": rows,
        "published_rows": comp if publish else [],
        "complementary_rows": [] if publish else comp,
    }
